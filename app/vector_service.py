"""Phase 4 – Document Parsing and Local Vector Indexing.

Vector Service
--------------
Manages a ChromaDB PersistentClient for session-scoped syllabus ingestion and
semantic retrieval.

Design decisions
~~~~~~~~~~~~~~~~
* **Embeddings**: ``sentence-transformers/all-MiniLM-L6-v2`` loaded directly
  via the ``sentence-transformers`` library.  This bypasses the
  ``langchain-huggingface`` wrapper (which pulls in transformers TF integration
  code that conflicts with Keras 3 in this environment) while still using the
  exact same model weights.

* **Single shared collection**: All sessions write into one Chroma collection
  (``"syllabi"``) and use a ``session_id`` metadata field for filtering.  This
  avoids the overhead of creating/dropping per-session collections while still
  keeping retrieval scoped to the caller's documents.

* **Chunk strategy**: 800-character chunks with 120-character overlap using
  ``RecursiveCharacterTextSplitter``.  This keeps chunk sizes within the
  embedding model's 256-token sweet spot while preserving sentence boundaries.

* **Idempotent upsert**: Documents are added with deterministic IDs
  (``{session_id}::{chunk_index}``) so re-uploading a revised syllabus for the
  same session replaces old chunks rather than duplicating them.

* **PDF extraction**: ``PyMuPDF`` (``fitz``) handles multi-column layouts
  robustly and is already present in the environment.
"""

from __future__ import annotations

import logging
import os
from functools import lru_cache
from pathlib import Path
from typing import cast

import chromadb
import fitz  # PyMuPDF
from chromadb import Collection
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Configuration constants
# ---------------------------------------------------------------------------

_PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Chunk parameters tuned for all-MiniLM-L6-v2 (256-token context window).
_CHUNK_SIZE: int = 800       # characters — safely under 256 tokens for English
_CHUNK_OVERLAP: int = 120    # overlap to avoid cutting mid-sentence context

# Collection name inside the Chroma database.
_COLLECTION_NAME: str = "syllabi"

# Embedding model — downloaded on first use, then cached in HF_HOME.
_EMBEDDING_MODEL: str = "sentence-transformers/all-MiniLM-L6-v2"

# ---------------------------------------------------------------------------
# Path resolution (mirrors agent.py priority logic)
# ---------------------------------------------------------------------------

def _resolve_chroma_path() -> str:
    """Return the ChromaDB persistence directory, honouring env-var overrides.

    Priority:
    1. ``CHROMA_DB_PATH`` env-var (ops/CI override).
    2. ``/workspace/chroma_db`` when that mount point exists (container).
    3. ``<project_root>/chroma_db`` for local development.
    """
    env_override = os.environ.get("CHROMA_DB_PATH")
    if env_override:
        Path(env_override).mkdir(parents=True, exist_ok=True)
        return env_override

    container_dir = Path("/workspace/chroma_db")
    if Path("/workspace").exists():
        container_dir.mkdir(parents=True, exist_ok=True)
        return str(container_dir)

    local_dir = _PROJECT_ROOT / "chroma_db"
    local_dir.mkdir(parents=True, exist_ok=True)
    return str(local_dir)


CHROMA_PATH: str = _resolve_chroma_path()

# ---------------------------------------------------------------------------
# Lazily initialised singletons
# ---------------------------------------------------------------------------

@lru_cache(maxsize=1)
def _get_embedding_model() -> SentenceTransformer:
    """Return a cached SentenceTransformer model instance.

    ``lru_cache`` ensures the model weights are loaded exactly once per process
    lifetime.  Loading takes ~1 s on first call and must not repeat per request.
    The model is pinned to CPU; enable GPU by changing ``device`` to ``"cuda"``
    if the container has a CUDA-capable GPU available.
    """
    logger.info("Loading embedding model: %s", _EMBEDDING_MODEL)
    return SentenceTransformer(_EMBEDDING_MODEL, device="cpu")


@lru_cache(maxsize=1)
def _get_chroma_client() -> chromadb.PersistentClient:
    """Return a cached ChromaDB PersistentClient rooted at CHROMA_PATH."""
    logger.info("Initialising ChromaDB PersistentClient at: %s", CHROMA_PATH)
    return chromadb.PersistentClient(path=CHROMA_PATH)


def _get_collection() -> Collection:
    """Return (or create) the shared syllabus collection.

    ``get_or_create_collection`` is idempotent — it returns the existing
    collection on subsequent calls without resetting its data.
    """
    client = _get_chroma_client()
    return client.get_or_create_collection(
        name=_COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},  # cosine distance for semantic search
    )


# ---------------------------------------------------------------------------
# Text splitter (module-level singleton — stateless, safe to share)
# ---------------------------------------------------------------------------

_SPLITTER = RecursiveCharacterTextSplitter(
    chunk_size=_CHUNK_SIZE,
    chunk_overlap=_CHUNK_OVERLAP,
    separators=["\n\n", "\n", ". ", " ", ""],  # prefer paragraph/sentence breaks
)

# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def extract_text_from_pdf(pdf_bytes: bytes) -> str:
    """Extract plain text from a PDF byte payload using PyMuPDF.

    Args:
        pdf_bytes: Raw bytes of a PDF file as received from an upload.

    Returns:
        Concatenated plain text across all pages, page-separated by ``\\n\\n``.

    Raises:
        ValueError: If the bytes cannot be parsed as a valid PDF.
    """
    try:
        doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    except Exception as exc:
        raise ValueError(f"Could not open PDF: {exc}") from exc

    pages: list[str] = []
    for page in doc:
        text = page.get_text("text")  # type: ignore[arg-type]
        if text.strip():
            pages.append(text.strip())

    doc.close()

    if not pages:
        raise ValueError("PDF contains no extractable text (may be image-only).")

    return "\n\n".join(pages)


def ingest_syllabus_text(text: str, session_id: str) -> dict[str, int]:
    """Chunk, embed, and upsert syllabus text into the session-scoped collection.

    This is the primary ingestion entry point called by the upload route handler.
    Using deterministic chunk IDs means repeated calls for the same ``session_id``
    perform an upsert — old vectors are overwritten rather than duplicated.

    Args:
        text: Raw plaintext content of the academic syllabus.
        session_id: Caller-supplied session identifier used as a metadata tag
            and as a component of each chunk's document ID.

    Returns:
        A summary dict: ``{"session_id": ..., "chunks_indexed": N}``.

    Raises:
        ValueError: If ``text`` is empty after stripping whitespace.
    """
    if not text or not text.strip():
        raise ValueError("Syllabus text must not be empty.")

    # 1. Split into semantically coherent chunks.
    chunks: list[str] = _SPLITTER.split_text(text)
    if not chunks:
        raise ValueError("Text produced zero chunks after splitting.")

    logger.info(
        "Ingesting %d chunk(s) for session_id=%r into collection=%r",
        len(chunks),
        session_id,
        _COLLECTION_NAME,
    )

    # 2. Compute embeddings for all chunks in one batched call.
    model = _get_embedding_model()
    embeddings: list[list[float]] = cast(
        list[list[float]],
        model.encode(chunks, normalize_embeddings=True).tolist(),
    )

    # 3. Build deterministic IDs so upsert is idempotent per session.
    doc_ids: list[str] = [f"{session_id}::{i}" for i in range(len(chunks))]
    metadatas: list[dict[str, str]] = [
        {"session_id": session_id, "chunk_index": str(i)}
        for i in range(len(chunks))
    ]

    # 4. Upsert into Chroma (adds new, updates existing by ID).
    collection = _get_collection()
    collection.upsert(
        ids=doc_ids,
        embeddings=embeddings,
        documents=chunks,
        metadatas=metadatas,
    )

    logger.info("Upsert complete for session_id=%r (%d chunks).", session_id, len(chunks))
    return {"session_id": session_id, "chunks_indexed": len(chunks)}


def query_syllabus(query: str, session_id: str, n_results: int = 4) -> str:
    """Retrieve the top-k most semantically relevant syllabus passages.

    Filters results to the caller's session so one user never sees another
    user's documents.

    Args:
        query: Natural-language question or keyword string from the agent.
        session_id: Scopes the search to documents ingested under this session.
        n_results: Maximum number of passages to return (default 4).

    Returns:
        A formatted string of ranked passages ready to be injected into the
        agent's context, or a clear "no documents" message when the session
        has not yet uploaded a syllabus.
    """
    collection = _get_collection()

    # Guard: check whether this session has any documents before querying.
    existing = collection.get(where={"session_id": session_id}, limit=1)
    if not existing["ids"]:
        return (
            f"No syllabus documents have been indexed for session '{session_id}'. "
            "Please upload a syllabus via POST /upload_syllabus first."
        )

    # Embed the query using the same model as ingestion (critical for cosine match).
    model = _get_embedding_model()
    query_embedding: list[float] = cast(
        list[float],
        model.encode([query], normalize_embeddings=True).tolist()[0],
    )

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=min(n_results, len(existing["ids"])),
        where={"session_id": session_id},
        include=["documents", "distances"],
    )

    passages: list[str] = results.get("documents", [[]])[0]
    distances: list[float] = results.get("distances", [[]])[0]

    if not passages:
        return "No relevant passages found for your query."

    formatted_passages: list[str] = []
    for rank, (passage, distance) in enumerate(zip(passages, distances), start=1):
        # Convert cosine distance → similarity score for readability.
        similarity = round(1.0 - distance, 4)
        formatted_passages.append(
            f"[Passage {rank} | similarity={similarity}]\n{passage.strip()}"
        )

    return "\n\n---\n\n".join(formatted_passages)
