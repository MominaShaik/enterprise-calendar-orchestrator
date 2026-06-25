"""Phase 6 – Supervisor-Worker Multi-Agent Architecture.

agent.py
--------
Refactors the single cyclic graph into a three-node Supervisor-Worker topology:

  ┌─────────────────────────────────────────────────────────────┐
  │                  SUPERVISOR GRAPH (root)                    │
  │                                                             │
  │   START ──► supervisor_router                               │
  │                    │                                        │
  │       ┌────────────┼───────────────┐                       │
  │       ▼            ▼               ▼                       │
  │  syllabus_     calendar_        END                        │
  │  analyst       orchestrator                                │
  │  (subgraph)    (subgraph)                                  │
  │       │            │                                        │
  │       └─────┬──────┘                                       │
  │             ▼                                               │
  │       supervisor_router  (re-evaluation after tool work)   │
  │             │                                               │
  │             ▼                                               │
  │            END                                              │
  └─────────────────────────────────────────────────────────────┘

Worker subgraphs
~~~~~~~~~~~~~~~~
* **SyllabusAnalystAgent** — owns ``query_academic_syllabus`` exclusively.
  Its ToolNode only carries the syllabus tool so it can never accidentally
  write to the calendar database.

* **CalendarOrchestratorAgent** — owns ``get_current_calendar`` and
  ``schedule_event``.  Handles transactional conflict resolution and the
  cyclic self-correction loop when a 409 overlap is detected.

Supervisor Router
~~~~~~~~~~~~~~~~~
``supervisor_router`` is a pure decision node — it calls Gemini with a routing
system prompt and inspects the AI response to determine which worker should
receive the delegation, or whether the turn is complete and control should
return to END.

The routing decision is encoded as a conditional edge:

    "route_to_syllabus"     → syllabus_analyst   (subgraph node)
    "route_to_calendar"     → calendar_orchestrator (subgraph node)
    "route_to_end"          → END

AgentState extensions (Phase 6)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
``active_worker``   — tracks which worker is currently executing (or None).
``worker_error``    — carries structured error payloads from failed tool calls
                      back to the supervisor for multi-turn self-correction.
``delegation_path`` — append-only list of node names traversed this turn,
                      used for telemetry and debugging of cyclic correction.
"""

from __future__ import annotations

import asyncio
import os
import time
from pathlib import Path
from typing import Annotated, Any, Literal

from dotenv import load_dotenv
from langchain_core.messages import AIMessage, BaseMessage, SystemMessage
from langchain_core.runnables import RunnableConfig
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode
from typing_extensions import TypedDict

from app.telemetry import NodeTimer, configure_telemetry, emit_tool_telemetry
from app.tools import get_current_calendar, query_academic_syllabus, schedule_event

# ---------------------------------------------------------------------------
# Bootstrap
# ---------------------------------------------------------------------------

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(_PROJECT_ROOT / ".env")
configure_telemetry()

# ---------------------------------------------------------------------------
# DB path resolution (unchanged from Phase 3)
# ---------------------------------------------------------------------------

def _resolve_db_path() -> Path:
    env_override = os.environ.get("STATE_DB_PATH")
    if env_override:
        path = Path(env_override)
        path.parent.mkdir(parents=True, exist_ok=True)
        return path
    container_dir = Path("/workspace")
    if container_dir.exists():
        return container_dir / "state_db.sqlite"
    return _PROJECT_ROOT / "state_db.sqlite"


DB_PATH: Path = _resolve_db_path()

# ---------------------------------------------------------------------------
# LLM singletons — one per worker + one for the supervisor router
# ---------------------------------------------------------------------------

_supervisor_llm: ChatGoogleGenerativeAI | None = None
_calendar_llm: ChatGoogleGenerativeAI | None = None
_syllabus_llm: ChatGoogleGenerativeAI | None = None


def _resolve_gemini_api_key() -> str:
    api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    if not api_key:
        raise RuntimeError(
            "Gemini API key not found. Set GEMINI_API_KEY in your .env file."
        )
    return api_key


def _get_supervisor_llm() -> ChatGoogleGenerativeAI:
    """Lazily initialise the routing-only LLM (no tools bound)."""
    global _supervisor_llm
    if _supervisor_llm is None:
        _supervisor_llm = ChatGoogleGenerativeAI(
            model="gemini-2.5-flash",
            temperature=0,
            google_api_key=_resolve_gemini_api_key(),
        )
    return _supervisor_llm


def _get_calendar_llm() -> ChatGoogleGenerativeAI:
    """Lazily initialise the calendar-worker LLM with its tool subset."""
    global _calendar_llm
    if _calendar_llm is None:
        llm = ChatGoogleGenerativeAI(
            model="gemini-2.5-flash",
            temperature=0,
            google_api_key=_resolve_gemini_api_key(),
        )
        _calendar_llm = llm.bind_tools([get_current_calendar, schedule_event])
    return _calendar_llm


def _get_syllabus_llm() -> ChatGoogleGenerativeAI:
    """Lazily initialise the syllabus-worker LLM with its tool subset."""
    global _syllabus_llm
    if _syllabus_llm is None:
        llm = ChatGoogleGenerativeAI(
            model="gemini-2.5-flash",
            temperature=0,
            google_api_key=_resolve_gemini_api_key(),
        )
        _syllabus_llm = llm.bind_tools([query_academic_syllabus])
    return _syllabus_llm


# ---------------------------------------------------------------------------
# Shared AgentState schema
# ---------------------------------------------------------------------------

class AgentState(TypedDict):
    """Unified state container shared across the supervisor and all workers.

    Fields
    ------
    messages:
        Full conversation history.  ``add_messages`` reducer appends new
        messages without replacing existing ones, preserving cross-turn context.
    active_worker:
        Name of the worker subgraph currently executing (``"syllabus_analyst"``
        or ``"calendar_orchestrator"``), or ``None`` when control is at the
        supervisor or completed.
    worker_error:
        Structured error payload (e.g. a 409 conflict dict) returned by a
        worker tool call.  The supervisor reads this on the next cycle to
        decide whether to re-delegate or escalate.
    delegation_path:
        Append-only audit trail of node names traversed this turn.  Used by
        the telemetry layer and for debugging multi-turn correction loops.
    """

    messages: Annotated[list[BaseMessage], add_messages]
    active_worker: str | None
    worker_error: dict[str, Any] | None
    delegation_path: list[str]


# ---------------------------------------------------------------------------
# Supervisor Router Node
# ---------------------------------------------------------------------------

_SUPERVISOR_SYSTEM = SystemMessage(
    content=(
        "You are a Supervisor Router for an enterprise academic calendar assistant. "
        "Your only job is to decide which specialised worker should handle the current "
        "conversational turn, or whether the turn is fully complete.\n\n"
        "ROUTING RULES:\n"
        "- If the user is asking about course deadlines, assignment due dates, exam dates, "
        "  grading policies, syllabi, or any course-specific academic document: "
        "  respond with exactly the word: route_to_syllabus\n"
        "- If the user is asking to view, schedule, check conflicts in, or manage calendar "
        "  events: respond with exactly the word: route_to_calendar\n"
        "- If the previous worker has already produced a final answer and no further tool "
        "  calls are needed: respond with exactly the word: route_to_end\n\n"
        "Do NOT include any other text. Output only one of: "
        "route_to_syllabus | route_to_calendar | route_to_end"
    )
)

_VALID_ROUTES = frozenset(
    {"route_to_syllabus", "route_to_calendar", "route_to_end"}
)


async def supervisor_router(state: AgentState, config: RunnableConfig) -> dict[str, Any]:
    """Evaluate conversation history and emit a routing decision.

    The supervisor LLM receives the full message history plus the routing
    system prompt.  Its response content is stripped and matched against the
    three valid routing tokens.  An unrecognised response defaults to
    ``route_to_end`` to prevent infinite loops.
    """
    session_id: str = (
        ((config.get("configurable") if isinstance(config, dict) else getattr(config, "configurable", {})) or {}).get("thread_id") or "unknown"
    )

    async with NodeTimer("supervisor_router", session_id) as timer:
        response: AIMessage = await asyncio.get_event_loop().run_in_executor(
            None,
            lambda: _get_supervisor_llm().invoke(
                [_SUPERVISOR_SYSTEM] + state["messages"]
            ),
        )
        timer.messages = [response]

    route_token = (response.content or "").strip().lower()

    # Graceful fallback: any unrecognised output → end the turn.
    if route_token not in _VALID_ROUTES:
        route_token = "route_to_end"

    return {
        "messages": [response],
        "active_worker": route_token,
        "delegation_path": state.get("delegation_path", []) + ["supervisor_router"],
        "worker_error": None,
    }


def _supervisor_edge(state: AgentState) -> Literal[
    "syllabus_analyst", "calendar_orchestrator", "__end__"
]:
    """Conditional edge function — maps routing token to subgraph node name."""
    route = state.get("active_worker") or "route_to_end"
    if route == "route_to_syllabus":
        return "syllabus_analyst"
    if route == "route_to_calendar":
        return "calendar_orchestrator"
    return END


# ---------------------------------------------------------------------------
# SyllabusAnalystAgent — worker subgraph
# ---------------------------------------------------------------------------

_SYLLABUS_SYSTEM = SystemMessage(
    content=(
        "You are the Syllabus Analyst Agent. You have exclusive access to the "
        "query_academic_syllabus tool. When asked about course content, deadlines, "
        "policies, or any syllabus-related information, you MUST call this tool "
        "before answering. The session_id is resolved automatically from the runtime "
        "environment — do NOT pass it manually or ask the user for it."
    )
)


def _session_id_from_config(config: RunnableConfig) -> str:
    """Extract thread_id from a RunnableConfig or plain dict config."""
    if isinstance(config, dict):
        return (config.get("configurable") or {}).get("thread_id") or "unknown"
    return (getattr(config, "configurable", None) or {}).get("thread_id") or "unknown"


_SYLLABUS_TOOL_NODE = ToolNode([query_academic_syllabus])


async def syllabus_agent_node(
    state: AgentState, config: RunnableConfig
) -> dict[str, Any]:
    """LLM invocation node for the SyllabusAnalystAgent."""
    session_id = _session_id_from_config(config)
    async with NodeTimer("syllabus_agent", session_id, worker="syllabus_analyst") as timer:
        response: AIMessage = await asyncio.get_event_loop().run_in_executor(
            None,
            lambda: _get_syllabus_llm().invoke(
                [_SYLLABUS_SYSTEM] + state["messages"]
            ),
        )
        timer.messages = [response]

    return {
        "messages": [response],
        "active_worker": "syllabus_analyst",
        "delegation_path": state.get("delegation_path", []) + ["syllabus_agent"],
    }


async def syllabus_tools_node(
    state: AgentState, config: RunnableConfig
) -> dict[str, Any]:
    """Instrumented ToolNode wrapper for the syllabus tool call."""
    session_id = _session_id_from_config(config)
    start = time.perf_counter()
    result = await _SYLLABUS_TOOL_NODE.ainvoke(state, config)
    latency = (time.perf_counter() - start) * 1_000

    # Extract tool name from the last AI message's tool_calls for telemetry.
    tool_name = "query_academic_syllabus"
    await emit_tool_telemetry(
        node_name="syllabus_tools",
        session_id=session_id,
        tool_name=tool_name,
        latency_ms=latency,
        outcome="success",
        worker="syllabus_analyst",
    )

    new_messages = result.get("messages", [])
    return {
        "messages": new_messages,
        "delegation_path": state.get("delegation_path", []) + ["syllabus_tools"],
    }


def _syllabus_should_continue(
    state: AgentState,
) -> Literal["syllabus_tools", "__end__"]:
    """Route within the syllabus subgraph: call tools or return to supervisor."""
    messages = state.get("messages", [])
    if not messages:
        return END
    last = messages[-1]
    tool_calls = getattr(last, "tool_calls", None) or []
    return "syllabus_tools" if tool_calls else END


def _build_syllabus_subgraph() -> StateGraph:
    """Construct the SyllabusAnalystAgent subgraph (uncompiled)."""
    wf = StateGraph(AgentState)
    wf.add_node("syllabus_agent", syllabus_agent_node)
    wf.add_node("syllabus_tools", syllabus_tools_node)
    wf.set_entry_point("syllabus_agent")
    wf.add_conditional_edges(
        "syllabus_agent",
        _syllabus_should_continue,
        {"syllabus_tools": "syllabus_tools", END: END},
    )
    wf.add_edge("syllabus_tools", "syllabus_agent")
    return wf


# ---------------------------------------------------------------------------
# CalendarOrchestratorAgent — worker subgraph
# ---------------------------------------------------------------------------

_CALENDAR_SYSTEM = SystemMessage(
    content=(
        "You are the Calendar Orchestrator Agent. You have exclusive access to the "
        "get_current_calendar and schedule_event tools. "
        "When scheduling events, always retrieve the current calendar first to check "
        "for conflicts. If schedule_event returns a 409 conflict error, inspect the "
        "calendar again and propose an alternative non-overlapping time slot, then "
        "book it autonomously without asking the user."
    )
)

_CALENDAR_TOOL_NODE = ToolNode([get_current_calendar, schedule_event])


async def calendar_agent_node(
    state: AgentState, config: RunnableConfig
) -> dict[str, Any]:
    """LLM invocation node for the CalendarOrchestratorAgent."""
    session_id = _session_id_from_config(config)
    async with NodeTimer(
        "calendar_agent", session_id, worker="calendar_orchestrator"
    ) as timer:
        response: AIMessage = await asyncio.get_event_loop().run_in_executor(
            None,
            lambda: _get_calendar_llm().invoke(
                [_CALENDAR_SYSTEM] + state["messages"]
            ),
        )
        timer.messages = [response]

    return {
        "messages": [response],
        "active_worker": "calendar_orchestrator",
        "delegation_path": state.get("delegation_path", []) + ["calendar_agent"],
    }


async def calendar_tools_node(
    state: AgentState, config: RunnableConfig
) -> dict[str, Any]:
    """Instrumented ToolNode wrapper for calendar tool calls."""
    session_id = _session_id_from_config(config)

    # Identify which tools are about to be called for telemetry.
    messages = state.get("messages", [])
    last = messages[-1] if messages else None
    pending_calls: list[str] = []
    if last is not None:
        pending_calls = [
            tc.get("name", "unknown")
            for tc in (getattr(last, "tool_calls", None) or [])
        ]

    start = time.perf_counter()
    result = await _CALENDAR_TOOL_NODE.ainvoke(state, config)
    latency = (time.perf_counter() - start) * 1_000

    # Emit one telemetry record per tool that was called.
    tool_messages = result.get("messages", [])
    for i, tool_name in enumerate(pending_calls):
        # Attempt to read outcome from the ToolMessage content.
        outcome = "success"
        if i < len(tool_messages):
            content = getattr(tool_messages[i], "content", "") or ""
            if '"code": 409' in content or '"status": "error"' in content:
                outcome = "error"
        await emit_tool_telemetry(
            node_name="calendar_tools",
            session_id=session_id,
            tool_name=tool_name,
            latency_ms=latency / max(len(pending_calls), 1),
            outcome=outcome,
            worker="calendar_orchestrator",
        )

    # Surface the first error payload back to the supervisor state.
    worker_error: dict[str, Any] | None = None
    for tm in tool_messages:
        content_str = getattr(tm, "content", "") or ""
        if '"code": 409' in content_str or '"status": "error"' in content_str:
            try:
                import json as _json
                worker_error = _json.loads(content_str)
            except Exception:
                worker_error = {"raw": content_str}
            break

    return {
        "messages": tool_messages,
        "worker_error": worker_error,
        "delegation_path": state.get("delegation_path", []) + ["calendar_tools"],
    }


def _calendar_should_continue(
    state: AgentState,
) -> Literal["calendar_tools", "__end__"]:
    """Route within the calendar subgraph: call tools or exit to supervisor."""
    messages = state.get("messages", [])
    if not messages:
        return END
    last = messages[-1]
    tool_calls = getattr(last, "tool_calls", None) or []
    return "calendar_tools" if tool_calls else END


def _build_calendar_subgraph() -> StateGraph:
    """Construct the CalendarOrchestratorAgent subgraph (uncompiled)."""
    wf = StateGraph(AgentState)
    wf.add_node("calendar_agent", calendar_agent_node)
    wf.add_node("calendar_tools", calendar_tools_node)
    wf.set_entry_point("calendar_agent")
    wf.add_conditional_edges(
        "calendar_agent",
        _calendar_should_continue,
        {"calendar_tools": "calendar_tools", END: END},
    )
    wf.add_edge("calendar_tools", "calendar_agent")
    return wf


# ---------------------------------------------------------------------------
# Root Supervisor Graph factory
# ---------------------------------------------------------------------------

def _build_supervisor_workflow() -> StateGraph:
    """Compose the supervisor graph with both worker subgraphs as nodes.

    The worker subgraphs are compiled without a checkpointer — only the root
    supervisor graph receives the checkpointer at ``build_persistent_graph``
    time.  This ensures all state transitions across all nodes are captured in
    a single checkpoint store per thread_id.
    """
    # Compile worker subgraphs (no checkpointer — root owns checkpointing).
    syllabus_subgraph = _build_syllabus_subgraph().compile()
    calendar_subgraph = _build_calendar_subgraph().compile()

    # Root supervisor graph.
    supervisor = StateGraph(AgentState)

    supervisor.add_node("supervisor_router", supervisor_router)
    supervisor.add_node("syllabus_analyst", syllabus_subgraph)
    supervisor.add_node("calendar_orchestrator", calendar_subgraph)

    supervisor.set_entry_point("supervisor_router")

    supervisor.add_conditional_edges(
        "supervisor_router",
        _supervisor_edge,
        {
            "syllabus_analyst": "syllabus_analyst",
            "calendar_orchestrator": "calendar_orchestrator",
            END: END,
        },
    )

    # After either worker completes, return to the supervisor for
    # re-evaluation — this enables multi-turn self-correction loops.
    supervisor.add_edge("syllabus_analyst", "supervisor_router")
    supervisor.add_edge("calendar_orchestrator", "supervisor_router")

    return supervisor


def build_persistent_graph(checkpointer: AsyncSqliteSaver):
    """Compile the supervisor workflow with the durable async checkpointer.

    The checkpointer is injected at compile time so that every node transition
    across the supervisor and both worker subgraphs is atomically written to
    ``state_db.sqlite`` under the caller's ``thread_id``.

    Args:
        checkpointer: An open ``AsyncSqliteSaver`` instance managed by the
            FastAPI lifespan context manager.

    Returns:
        A compiled ``CompiledStateGraph`` ready for ``astream``.
    """
    return _build_supervisor_workflow().compile(checkpointer=checkpointer)
