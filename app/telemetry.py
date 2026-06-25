"""Phase 6 – Structured Asynchronous Telemetry Engine.

telemetry.py
------------
Provides a non-blocking structured JSON telemetry layer that instruments every
node entry and tool-call exit in the LangGraph multi-agent lifecycle.

Design principles
~~~~~~~~~~~~~~~~~
* **Zero event-loop blocking** — all log I/O is dispatched through
  ``asyncio.get_event_loop().run_in_executor(None, ...)`` so the synchronous
  ``logging.StreamHandler`` write never stalls a FastAPI coroutine.

* **Structured JSON payloads** — every record is a self-contained JSON object
  on a single line, suitable for ingestion by log aggregators (Datadog, Loki,
  CloudWatch Logs Insights) without any additional parsing pipeline.

* **Precise latency tracking** — ``NodeTimer`` is a lightweight async context
  manager that records ``time.perf_counter()`` walls around node execution and
  reports ``latency_ms`` to four decimal places.

* **Token-span capture** — when a Gemini ``response_metadata`` dict is present
  on an ``AIMessage``, the ``input_token_count`` and ``candidates_token_count``
  fields are extracted and included in the telemetry payload.  These fields are
  present in ``langchain-google-genai >= 2.0`` response metadata; the extractor
  degrades gracefully to ``null`` when the metadata is absent.

* **Single handler initialisation** — ``configure_telemetry()`` is idempotent;
  calling it multiple times (e.g. during test reloads) does not duplicate
  handlers.
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from typing import Any, AsyncIterator

# ---------------------------------------------------------------------------
# Logger configuration
# ---------------------------------------------------------------------------

TELEMETRY_LOGGER_NAME = "orchestrator.telemetry"

_telemetry_logger = logging.getLogger(TELEMETRY_LOGGER_NAME)


def configure_telemetry(level: int = logging.INFO) -> None:
    """Attach a stdout StreamHandler to the telemetry logger if not yet present.

    Safe to call multiple times — idempotent guard prevents handler duplication
    on hot-reload or repeated test invocations.

    Args:
        level: Logging level for the telemetry channel (default ``INFO``).
    """
    if _telemetry_logger.handlers:
        return  # already configured — skip

    handler = logging.StreamHandler()
    handler.setFormatter(logging.Formatter("%(message)s"))  # raw JSON only
    _telemetry_logger.addHandler(handler)
    _telemetry_logger.setLevel(level)
    _telemetry_logger.propagate = False  # prevent double-emission to root logger


# ---------------------------------------------------------------------------
# Async emit helper
# ---------------------------------------------------------------------------

def _emit_sync(record: str) -> None:
    """Synchronous log write — runs inside a thread-pool executor."""
    _telemetry_logger.info(record)


async def _emit_async(payload: dict[str, Any]) -> None:
    """Serialise *payload* to JSON and write it off the event loop.

    Uses ``run_in_executor(None, ...)`` which dispatches to the default
    ``ThreadPoolExecutor``.  For a telemetry-grade workload (small JSON
    strings, sub-millisecond I/O) this provides sufficient throughput without
    the overhead of a dedicated logging thread.
    """
    record = json.dumps(payload, default=str)
    loop = asyncio.get_event_loop()
    await loop.run_in_executor(None, _emit_sync, record)


# ---------------------------------------------------------------------------
# Token-usage extractor
# ---------------------------------------------------------------------------

def _extract_token_usage(messages: list[Any]) -> dict[str, int | None]:
    """Extract input/output token counts from the last AIMessage if available.

    Gemini response metadata keys (``langchain-google-genai >= 2.0``):
    - ``input_token_count``  — prompt tokens consumed
    - ``candidates_token_count`` — completion tokens generated

    Returns a dict with both keys; values are ``None`` when not resolvable.
    """
    result: dict[str, int | None] = {
        "input_tokens": None,
        "output_tokens": None,
    }

    if not messages:
        return result

    # Walk backwards to find the most recent AIMessage with response_metadata.
    for msg in reversed(messages):
        metadata: dict[str, Any] = getattr(msg, "response_metadata", None) or {}
        if not metadata:
            continue
        usage = metadata.get("usage_metadata") or metadata
        input_tokens = (
            usage.get("input_token_count")
            or usage.get("prompt_token_count")
            or usage.get("input_tokens")
        )
        output_tokens = (
            usage.get("candidates_token_count")
            or usage.get("completion_token_count")
            or usage.get("output_tokens")
        )
        if input_tokens is not None or output_tokens is not None:
            result["input_tokens"] = input_tokens
            result["output_tokens"] = output_tokens
            break

    return result


# ---------------------------------------------------------------------------
# NodeTimer — async context manager for per-node latency instrumentation
# ---------------------------------------------------------------------------

class NodeTimer:
    """Async context manager that measures node execution wall-clock time.

    Usage inside a LangGraph node::

        async with NodeTimer("supervisor", session_id) as timer:
            result = some_computation()
            timer.messages = result.get("messages", [])
        # telemetry record emitted automatically on __aexit__

    Attributes:
        node_name:   Name of the graph node being timed.
        session_id:  LangGraph thread_id for the active session.
        worker:      Optional worker label for supervisor delegation tracking.
        messages:    Set by the caller to enable token-usage extraction.
    """

    __slots__ = ("node_name", "session_id", "worker", "messages", "_start")

    def __init__(
        self,
        node_name: str,
        session_id: str,
        worker: str | None = None,
    ) -> None:
        self.node_name = node_name
        self.session_id = session_id
        self.worker = worker
        self.messages: list[Any] = []
        self._start: float = 0.0

    async def __aenter__(self) -> "NodeTimer":
        self._start = time.perf_counter()
        await _emit_async(
            {
                "event": "node_enter",
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "node_name": self.node_name,
                "session_id": self.session_id,
                "worker": self.worker,
                "latency_ms": None,
                "token_usage": None,
            }
        )
        return self

    async def __aexit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        latency_ms = round((time.perf_counter() - self._start) * 1_000, 4)
        token_usage = _extract_token_usage(self.messages)
        await _emit_async(
            {
                "event": "node_exit",
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "node_name": self.node_name,
                "session_id": self.session_id,
                "worker": self.worker,
                "latency_ms": latency_ms,
                "token_usage": token_usage,
                "error": str(exc_val) if exc_val is not None else None,
            }
        )


# ---------------------------------------------------------------------------
# Tool-call telemetry helper
# ---------------------------------------------------------------------------

async def emit_tool_telemetry(
    *,
    node_name: str,
    session_id: str,
    tool_name: str,
    latency_ms: float,
    outcome: str,
    worker: str | None = None,
) -> None:
    """Emit a structured telemetry record for a completed tool invocation.

    Args:
        node_name:   Graph node that owns this tool (e.g. ``"calendar_tools"``).
        session_id:  Active LangGraph thread_id.
        tool_name:   Name of the tool that was called.
        latency_ms:  Wall-clock execution time of the tool in milliseconds.
        outcome:     ``"success"`` or ``"error"`` — from the tool's return payload.
        worker:      Worker subgraph label if applicable.
    """
    await _emit_async(
        {
            "event": "tool_exit",
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "node_name": node_name,
            "session_id": session_id,
            "worker": worker,
            "tool_name": tool_name,
            "latency_ms": round(latency_ms, 4),
            "outcome": outcome,
            "token_usage": None,
        }
    )


# ---------------------------------------------------------------------------
# Session-level span context manager
# ---------------------------------------------------------------------------

@asynccontextmanager
async def session_span(session_id: str) -> AsyncIterator[None]:
    """Async context manager that emits session-open / session-close events.

    Wraps the full ``_stream_agent_execution`` generator in ``main.py`` to
    bookend the entire multi-agent turn with entry and exit telemetry.

    Usage::

        async with session_span(session_id):
            async for event in graph.astream(...):
                ...
    """
    await _emit_async(
        {
            "event": "session_start",
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "session_id": session_id,
            "node_name": "session",
            "latency_ms": None,
            "token_usage": None,
        }
    )
    start = time.perf_counter()
    try:
        yield
    finally:
        total_ms = round((time.perf_counter() - start) * 1_000, 4)
        await _emit_async(
            {
                "event": "session_end",
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "session_id": session_id,
                "node_name": "session",
                "latency_ms": total_ms,
                "token_usage": None,
            }
        )
