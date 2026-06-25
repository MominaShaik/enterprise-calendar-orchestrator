"""LangChain tool definitions for the academic calendar and syllabus retrieval.

Phase 5 – Production Database Backend
--------------------------------------
``get_current_calendar`` and ``schedule_event`` now read/write through
SQLAlchemy sessions backed by PostgreSQL (or SQLite in development).
The in-memory ``MOCK_CALENDAR_DB`` list has been removed entirely.

All database I/O is wrapped in ``get_db_session()`` which guarantees
commit-on-success and rollback-on-exception without any manual try/finally
noise at the call site.

Phase 4 additions
-----------------
``query_academic_syllabus`` performs semantic search over ChromaDB using
the ``InjectedToolArg`` pattern so the session_id is resolved automatically
from the LangGraph runtime config rather than being passed by the LLM.
"""

from __future__ import annotations

import logging
import uuid
from datetime import datetime
from typing import Annotated, Any

from langchain_core.runnables import RunnableConfig
from langchain_core.tools import InjectedToolArg, tool
from sqlalchemy import and_

from app.database import CalendarEvent, get_db_session

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Internal datetime helpers
# ---------------------------------------------------------------------------

def _parse_iso_datetime(value: str) -> datetime:
    """Parse an ISO-8601 string to a timezone-naive UTC datetime.

    Strips the UTC ``Z`` / ``+00:00`` offset and returns a naive datetime so
    all stored values are homogeneous regardless of how the LLM formats the
    input string.  Mixed-offset comparisons inside SQLAlchemy would raise on
    some dialects, so naïve UTC is the safest common denominator.
    """
    normalized = value.strip().replace("Z", "+00:00")
    dt = datetime.fromisoformat(normalized)
    # Drop tzinfo to produce a naive UTC datetime for storage.
    return dt.replace(tzinfo=None)


def _new_event_id() -> str:
    """Generate a short unique event ID that is human-readable in tool output."""
    return f"evt-{uuid.uuid4().hex[:8]}"


# ---------------------------------------------------------------------------
# Calendar tools
# ---------------------------------------------------------------------------

@tool
def get_current_calendar() -> list[dict[str, str]]:
    """Return all events currently stored in the academic calendar database.

    Queries the ``calendar_events`` table and returns each row serialised to
    the same ``{"id", "title", "start_time", "end_time"}`` dictionary format
    that the agent state expects, keeping downstream consumers unchanged.
    """
    with get_db_session() as session:
        events: list[CalendarEvent] = (
            session.query(CalendarEvent)
            .order_by(CalendarEvent.start_time)
            .all()
        )
        # Materialise to plain dicts *before* the session closes so
        # lazy-loaded attributes are never accessed outside the session scope.
        return [evt.to_dict() for evt in events]


@tool
def schedule_event(title: str, start_time: str, end_time: str) -> dict[str, Any]:
    """Schedule a new academic event after validating for datetime conflicts.

    Performs the overlap check as a database query — ``new_start < existing_end
    AND existing_start < new_end`` — which is correct for any pair of
    half-open intervals and works identically on SQLite and PostgreSQL.

    Args:
        title: Human-readable title for the new event.
        start_time: Event start in ISO-8601 format (e.g. ``2025-06-24T10:00:00``).
        end_time:   Event end in ISO-8601 format.

    Returns:
        ``{"status": "success", "event": {...}}`` on a clean insert, or
        ``{"status": "error", "code": 409, "message": "..."}`` when an
        overlap is detected.  A 400-style dict is returned for invalid inputs.
    """
    # ------------------------------------------------------------------
    # 1. Parse and validate input datetimes.
    # ------------------------------------------------------------------
    try:
        new_start: datetime = _parse_iso_datetime(start_time)
        new_end: datetime = _parse_iso_datetime(end_time)
    except (ValueError, TypeError) as exc:
        return {
            "status": "error",
            "code": 400,
            "message": f"Invalid datetime format: {exc}",
        }

    if new_start >= new_end:
        return {
            "status": "error",
            "code": 400,
            "message": "start_time must be strictly before end_time.",
        }

    # ------------------------------------------------------------------
    # 2. Open a single session for both the conflict check and the insert.
    #    get_db_session() commits on clean exit and rolls back on exception.
    # ------------------------------------------------------------------
    with get_db_session() as session:

        # Overlap predicate: two intervals [A, B) and [C, D) overlap iff A < D AND C < B.
        conflict: CalendarEvent | None = (
            session.query(CalendarEvent)
            .filter(
                and_(
                    CalendarEvent.start_time < new_end,
                    CalendarEvent.end_time > new_start,
                )
            )
            .first()
        )

        if conflict is not None:
            return {
                "status": "error",
                "code": 409,
                "message": (
                    "Conflict detected: the requested slot overlaps with "
                    f"'{conflict.title}' "
                    f"({conflict.start_time.isoformat()} – "
                    f"{conflict.end_time.isoformat()})."
                ),
            }

        # ------------------------------------------------------------------
        # 3. No conflict — persist the new event.
        # ------------------------------------------------------------------
        new_event = CalendarEvent(
            id=_new_event_id(),
            title=title,
            start_time=new_start,
            end_time=new_end,
        )
        session.add(new_event)
        # session.commit() is called automatically by get_db_session() on exit.

        # Snapshot the dict *inside* the session while the object is still
        # attached, before commit() triggers expire_on_commit behaviour.
        event_dict = new_event.to_dict()

    logger.info("Scheduled new event: %s", event_dict)
    return {"status": "success", "event": event_dict}


# ---------------------------------------------------------------------------
# Syllabus retrieval tool (Phase 4 — unchanged)
# ---------------------------------------------------------------------------

@tool
def query_academic_syllabus(
    query: str,
    config: Annotated[RunnableConfig, InjectedToolArg],
) -> str:
    """Search the uploaded academic syllabus for assignment deadlines, policies, or schedules.

    Use this tool whenever the user asks about:
    - Assignment or project due dates
    - Exam or quiz schedules
    - Course grading policies
    - Reading lists or weekly topics
    - Any information typically found in a course syllabus

    Args:
        query: A natural-language question or keywords describing what you are
               looking for in the syllabus (e.g. "final project deadline",
               "late submission policy", "midterm exam date").
    """
    from app.vector_service import query_syllabus  # noqa: PLC0415

    if not query or not query.strip():
        return "query must not be empty."

    configurable = (
        (config.get("configurable") or {})
        if isinstance(config, dict)
        else (getattr(config, "configurable", None) or {})
    )
    session_id = (configurable.get("thread_id") or "").strip()

    if not session_id:
        return (
            "Error: Could not resolve the active session_id. "
            "Ensure session_id is passed correctly in the request."
        )

    return query_syllabus(query=query.strip(), session_id=session_id)
