"""FastAPI production entrypoint for the calendar orchestrator agent.

Phase 6 – Supervisor-Worker Multi-Agent Architecture
-----------------------------------------------------
The lifespan initialises the compiled supervisor graph (unchanged contract).
The streaming execution generator now wraps the full turn in a ``session_span``
telemetry context and emits structured NDJSON for supervisor routing decisions
alongside the existing token and node_update events.

Phase 5 – Production Relational Database
-----------------------------------------
The FastAPI lifespan now calls ``init_db()`` and ``seed_demo_events()`` from
``app/database.py`` before starting the LangGraph checkpointer, ensuring the
``calendar_events`` table exists and contains demo rows on a fresh install.
The calendar tools in ``app/tools.py`` now read/write through SQLAlchemy
sessions instead of the removed in-memory mock store.

Phase 4 – Document Parsing and Local Vector Indexing
------------------------------------------------------
* New endpoint: POST ``/upload_syllabus`` accepts either a multipart PDF/text
  file upload or a raw plaintext body alongside a ``session_id``.  It pipes the
  extracted text into ``vector_service.ingest_syllabus_text`` which chunks,
  embeds, and upserts the content into a session-scoped ChromaDB collection.

* The ``query_academic_syllabus`` tool registered in ``tools.py`` allows the
  Gemini agent to autonomously retrieve relevant syllabus passages during the
  cyclic graph loop without any changes to the graph topology.

Phase 3 – Production State Persistence
---------------------------------------
* The ``/stream_agent_updates`` endpoint now accepts a mandatory ``session_id``
  field.  This value is forwarded to LangGraph as the ``thread_id`` inside the
  ``configurable`` dict, enabling cross-request session continuity backed by
  the persistent SQLite checkpointer.

* The ``AsyncSqliteSaver`` is opened once at application startup (lifespan
  context manager) and closed cleanly on shutdown, so the same database
  connection pool is reused for all concurrent requests.  LangGraph's
  SQLite saver uses ``aiosqlite`` with ``check_same_thread=False`` and
  serialises schema setup with an asyncio ``Lock``, making it safe for
  concurrent access from multiple async coroutines inside a single process.
"""

from __future__ import annotations

import json
import logging
from collections.abc import AsyncIterator, AsyncGenerator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from fastapi import FastAPI, File, Form, HTTPException, UploadFile, status
from fastapi.responses import StreamingResponse
from langchain_core.messages import (
    AIMessageChunk,
    BaseMessage,
    HumanMessage,
    message_to_dict,
)
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from pydantic import BaseModel, Field, field_validator

# Load environment variables before importing graph components.
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(_PROJECT_ROOT / ".env")

from app.agent import DB_PATH, build_persistent_graph
from app.database import DATABASE_URL, init_db, seed_demo_events
from app.telemetry import configure_telemetry, session_span
from app.vector_service import CHROMA_PATH, extract_text_from_pdf, ingest_syllabus_text

configure_telemetry()

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Application lifespan – open / close the persistent checkpointer once
# ---------------------------------------------------------------------------

# Module-level reference populated by the lifespan context manager.
# All request handlers read from this slot; it is set before the server
# starts accepting connections and cleared only after the last request.
_compiled_graph = None


@asynccontextmanager
async def lifespan(application: FastAPI) -> AsyncGenerator[None, None]:
    """Initialise all persistent resources before accepting requests.

    Startup order
    ~~~~~~~~~~~~~
    1. Calendar DB (SQLAlchemy) — ``init_db()`` runs ``CREATE TABLE IF NOT
       EXISTS`` for ``calendar_events`` and seeds demo rows on a fresh install.
       This is synchronous and completes in milliseconds.
    2. LangGraph SQLite checkpointer — opened as an async context manager;
       the connection stays alive for the full server lifetime.
    3. Graph compilation — the compiled graph is stored in ``_compiled_graph``
       which all streaming request handlers reference.

    Shutdown order is the reverse: the graph reference is cleared first, then
    the checkpointer connection is closed cleanly by the async context manager.
    """
    global _compiled_graph

    # ------------------------------------------------------------------
    # Step 1: Relational calendar database
    # ------------------------------------------------------------------
    logger.info("Initialising calendar database (url=%s).", DATABASE_URL.split("@")[-1])
    init_db()          # CREATE TABLE IF NOT EXISTS — idempotent
    seed_demo_events() # no-op if table already has rows

    # ------------------------------------------------------------------
    # Step 2 & 3: LangGraph checkpointer + graph compilation
    # ------------------------------------------------------------------
    logger.info("Opening LangGraph SQLite checkpointer at: %s", DB_PATH)
    logger.info("ChromaDB vector store directory: %s", CHROMA_PATH)

    async with AsyncSqliteSaver.from_conn_string(str(DB_PATH)) as checkpointer:
        _compiled_graph = build_persistent_graph(checkpointer)
        logger.info("Persistent graph compiled and ready.")
        yield  # ← server accepts requests here

    # Reached only on graceful shutdown.
    _compiled_graph = None
    logger.info("LangGraph checkpointer connection closed.")


# ---------------------------------------------------------------------------
# FastAPI application
# ---------------------------------------------------------------------------

app = FastAPI(
    title="Enterprise Autonomous Calendar & Task Orchestrator",
    description=(
        "Production API exposing a LangGraph cyclic agent for academic calendar "
        "scheduling with real-time streaming updates, persistent session state, "
        "semantic syllabus retrieval via ChromaDB, and production-grade "
        "PostgreSQL/SQLite calendar event storage."
    ),
    version="6.0.0",
    lifespan=lifespan,
)

# ---------------------------------------------------------------------------
# Request / response schemas
# ---------------------------------------------------------------------------


class StreamAgentRequest(BaseModel):
    """Validated payload for initiating or resuming an agent streaming session.

    Attributes:
        session_id: Caller-supplied identifier that maps to a LangGraph
            ``thread_id``.  Reusing the same value across multiple requests
            causes the graph to resume from the last saved checkpoint, giving
            the appearance of a continuous conversation even across container
            restarts.
        message: Natural-language instruction for the calendar agent.
    """

    session_id: str = Field(
        ...,
        min_length=1,
        max_length=256,
        description=(
            "Unique session identifier.  Reuse the same value across requests "
            "to preserve conversational context (session replay via LangGraph "
            "thread checkpointing)."
        ),
        examples=["user-42-session-morning"],
    )

    message: str = Field(
        ...,
        min_length=1,
        max_length=8_000,
        description="Natural-language instruction for the calendar orchestrator agent.",
        examples=[
            "Retrieve my calendar and schedule Office Hours from 10:30 to 11:30 on 2025-06-24."
        ],
    )

    @field_validator("session_id")
    @classmethod
    def session_id_must_not_be_blank(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("session_id must not be empty or whitespace-only.")
        return stripped

    @field_validator("message")
    @classmethod
    def message_must_not_be_blank(cls, value: str) -> str:
        """Reject whitespace-only prompts before they reach the state graph."""
        stripped = value.strip()
        if not stripped:
            raise ValueError("message must not be empty or whitespace-only.")
        return stripped


# ---------------------------------------------------------------------------
# Serialisation helpers
# ---------------------------------------------------------------------------


def _serialize_message(message: BaseMessage) -> dict[str, Any]:
    """Convert a LangChain message into a JSON-serializable dictionary."""
    return message_to_dict(message)


def _serialize_message_chunk(chunk: AIMessageChunk) -> dict[str, Any]:
    """Convert a streamed LLM token chunk into a JSON-serializable dictionary."""
    payload: dict[str, Any] = {
        "type": chunk.type,
        "content": chunk.content,
    }
    if chunk.tool_call_chunks:
        payload["tool_call_chunks"] = chunk.tool_call_chunks
    if chunk.response_metadata:
        payload["response_metadata"] = chunk.response_metadata
    return payload


def _serialize_node_update(node_name: str, node_output: dict[str, Any]) -> dict[str, Any]:
    """Serialize a LangGraph node update into a structured stream event."""
    messages = node_output.get("messages", [])
    return {
        "event": "node_update",
        "node": node_name,
        "messages": [_serialize_message(message) for message in messages],
    }


# ---------------------------------------------------------------------------
# Streaming execution
# ---------------------------------------------------------------------------


async def _stream_agent_execution(
    user_message: str,
    session_id: str,
) -> AsyncIterator[str]:
    """Stream supervisor and worker node updates plus LLM token chunks.

    The full turn is wrapped in a ``session_span`` telemetry context manager
    that emits session-open and session-close telemetry records to stdout
    asynchronously without blocking the event loop.

    Event types emitted downstream:
    - ``"token"``        — incremental LLM output token from any worker
    - ``"node_update"``  — full message payload after any node completes
    - ``"routing"``      — supervisor routing decision (active_worker label)
    - ``"done"``         — terminal event with delegation_path audit trail
    - ``"error"``        — runtime or unexpected exception payload

    Args:
        user_message: The human turn to append to the conversation.
        session_id:   Maps to LangGraph ``thread_id`` for checkpoint lookup.

    Yields:
        Newline-delimited JSON strings, one per event.
    """
    if _compiled_graph is None:
        yield json.dumps({"event": "error", "detail": "Agent graph is not ready."}) + "\n"
        return

    graph_input: dict[str, Any] = {
        "messages": [HumanMessage(content=user_message)],
        "active_worker": None,
        "worker_error": None,
        "delegation_path": [],
    }
    config: dict[str, Any] = {"configurable": {"thread_id": session_id}}

    try:
        async with session_span(session_id):
            async for stream_mode, chunk in _compiled_graph.astream(
                graph_input,
                config=config,
                stream_mode=["updates", "messages"],
            ):
                if stream_mode == "updates":
                    for node_name, node_output in chunk.items():
                        # Emit routing decision as a dedicated event type so
                        # clients can render supervisor delegation visually.
                        active_worker = node_output.get("active_worker")
                        if node_name == "supervisor_router" and active_worker:
                            yield json.dumps(
                                {
                                    "event": "routing",
                                    "node": node_name,
                                    "active_worker": active_worker,
                                    "delegation_path": node_output.get(
                                        "delegation_path", []
                                    ),
                                },
                                default=str,
                            ) + "\n"

                        # Always emit the full node_update for all nodes.
                        event = _serialize_node_update(node_name, node_output)
                        yield json.dumps(event, default=str) + "\n"
                    continue

                if stream_mode == "messages":
                    message_chunk, metadata = chunk
                    if isinstance(message_chunk, AIMessageChunk):
                        token_event = {
                            "event": "token",
                            "message": _serialize_message_chunk(message_chunk),
                            "metadata": metadata,
                        }
                        yield json.dumps(token_event, default=str) + "\n"
                    continue

                # Catch-all for future stream modes.
                yield json.dumps(
                    {"event": "stream", "stream_mode": stream_mode, "data": chunk},
                    default=str,
                ) + "\n"

        # Retrieve the final state to include the delegation audit trail.
        final_state = await _compiled_graph.aget_state(config)
        delegation_path: list[str] = []
        if final_state and final_state.values:
            delegation_path = final_state.values.get("delegation_path", [])

        yield json.dumps(
            {
                "event": "done",
                "session_id": session_id,
                "delegation_path": delegation_path,
            }
        ) + "\n"

    except RuntimeError as exc:
        logger.exception("Agent runtime error during streaming (session=%s).", session_id)
        yield json.dumps({"event": "error", "detail": str(exc)}) + "\n"
    except Exception:
        logger.exception(
            "Unexpected error during agent streaming (session=%s).", session_id
        )
        yield (
            json.dumps(
                {
                    "event": "error",
                    "detail": "An unexpected error occurred while executing the agent.",
                }
            )
            + "\n"
        )


# ---------------------------------------------------------------------------
# Route handlers
# ---------------------------------------------------------------------------


@app.post(
    "/stream_agent_updates",
    response_class=StreamingResponse,
    status_code=status.HTTP_200_OK,
    summary="Stream agent execution updates in real time",
    response_description=(
        "Newline-delimited JSON (NDJSON) stream of agent events.  "
        "Provide the same ``session_id`` in subsequent requests to resume "
        "the conversation from the last persisted checkpoint."
    ),
)
async def stream_agent_updates(request: StreamAgentRequest) -> StreamingResponse:
    """Accept a user message, execute the cyclic agent graph, and stream updates.

    Session continuity is achieved by forwarding ``session_id`` as the
    LangGraph ``thread_id``; the ``AsyncSqliteSaver`` checkpointer
    transparently replays historical state before appending new turns.
    """
    return StreamingResponse(
        _stream_agent_execution(request.message, request.session_id),
        media_type="application/x-ndjson",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


# ---------------------------------------------------------------------------
# Syllabus upload endpoint (Phase 4)
# ---------------------------------------------------------------------------

# Maximum raw text accepted when the caller sends plain text instead of a file.
_MAX_RAW_TEXT_CHARS: int = 500_000  # ~125 k tokens — well above any real syllabus


class SyllabusUploadResponse(BaseModel):
    """Structured response returned after a successful syllabus ingestion."""

    session_id: str = Field(..., description="Session the documents were indexed under.")
    chunks_indexed: int = Field(..., description="Number of text chunks stored in ChromaDB.")
    source: str = Field(..., description="How the text was supplied: 'file' or 'text'.")
    detail: str = Field(..., description="Human-readable confirmation message.")


@app.post(
    "/upload_syllabus",
    response_model=SyllabusUploadResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Upload and index an academic syllabus for semantic retrieval",
    response_description=(
        "Confirmation that the syllabus has been chunked, embedded, and stored "
        "in the session-scoped ChromaDB collection."
    ),
)
async def upload_syllabus(
    session_id: str = Form(
        ...,
        min_length=1,
        max_length=256,
        description=(
            "Session identifier.  Must match the session_id used in "
            "/stream_agent_updates so the agent can retrieve these documents."
        ),
        examples=["user-42-session-morning"],
    ),
    file: UploadFile | None = File(
        default=None,
        description=(
            "Optional PDF or plain-text (.txt) file upload.  "
            "Provide either this or the 'text' field, not both."
        ),
    ),
    text: str | None = Form(
        default=None,
        description=(
            "Optional raw syllabus text.  "
            "Provide either this or the 'file' field, not both."
        ),
    ),
) -> SyllabusUploadResponse:
    """Accept a syllabus as a file upload or raw text and index it for retrieval.

    Exactly one of ``file`` or ``text`` must be supplied.

    Supported file types
    ~~~~~~~~~~~~~~~~~~~~
    * ``.pdf`` — text is extracted via PyMuPDF (scanned/image-only PDFs will
      raise a 422 error with a clear message).
    * ``.txt`` / ``.md`` / any plain-text content type — read directly as UTF-8.

    Idempotency
    ~~~~~~~~~~~
    Re-uploading a syllabus for the same ``session_id`` performs an upsert:
    existing chunks are replaced rather than duplicated.
    """
    # ------------------------------------------------------------------
    # 1. Input validation — exactly one source must be provided.
    # ------------------------------------------------------------------
    if file is None and not text:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Provide either a 'file' upload or a 'text' field — neither was received.",
        )
    if file is not None and text:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Provide either a 'file' upload or a 'text' field — not both.",
        )

    session_id = session_id.strip()
    if not session_id:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="session_id must not be whitespace-only.",
        )

    # ------------------------------------------------------------------
    # 2. Extract text from the chosen source.
    # ------------------------------------------------------------------
    source: str
    syllabus_text: str

    if file is not None:
        filename = (file.filename or "").lower()
        content_type = (file.content_type or "").lower()

        raw_bytes: bytes = await file.read()
        if not raw_bytes:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail="Uploaded file is empty.",
            )

        is_pdf = filename.endswith(".pdf") or "pdf" in content_type
        if is_pdf:
            try:
                syllabus_text = extract_text_from_pdf(raw_bytes)
            except ValueError as exc:
                raise HTTPException(
                    status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                    detail=str(exc),
                ) from exc
        else:
            # Treat everything else as UTF-8 plain text.
            try:
                syllabus_text = raw_bytes.decode("utf-8")
            except UnicodeDecodeError as exc:
                raise HTTPException(
                    status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                    detail=f"File is not valid UTF-8 text: {exc}",
                ) from exc

        source = "file"

    else:
        # text field path
        assert text is not None  # narrowing — already validated above
        if len(text) > _MAX_RAW_TEXT_CHARS:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail=(
                    f"Raw text exceeds the maximum allowed size of "
                    f"{_MAX_RAW_TEXT_CHARS:,} characters."
                ),
            )
        syllabus_text = text.strip()
        if not syllabus_text:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail="Provided text is empty or whitespace-only.",
            )
        source = "text"

    # ------------------------------------------------------------------
    # 3. Ingest into ChromaDB via vector_service.
    # ------------------------------------------------------------------
    try:
        result = ingest_syllabus_text(text=syllabus_text, session_id=session_id)
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=str(exc),
        ) from exc
    except Exception:
        logger.exception(
            "Unexpected error during syllabus ingestion (session=%s).", session_id
        )
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="An internal error occurred while indexing the syllabus.",
        )

    return SyllabusUploadResponse(
        session_id=result["session_id"],
        chunks_indexed=result["chunks_indexed"],
        source=source,
        detail=(
            f"Successfully indexed {result['chunks_indexed']} chunk(s) from the "
            f"uploaded {source} under session '{session_id}'. "
            "The agent will now search this content automatically when you ask "
            "about deadlines or course policies."
        ),
    )
