"""Agentic evidence retrieval for MED-COPILOT, implemented as a LangGraph StateGraph.

This is a drop-in alternative to ``scripts.med_copilot_agent.run_retrieval_agent``: same
signature, same return value, same diagnostics, same exceptions. Only the control flow differs:
the hand-written ``for turn in range(...)`` loop is replaced by an explicit graph.

    START -> call_model -> validate -+-> search  -> call_model ... (or turn_cap -> raise)
                ^                    +-> correct -> call_model
                |                    +-> finish  -> END
                +--------------------+

* ``call_model``  one OpenAI chat-completions request (tool_choice forced when a source is still
                  required or the search budget is spent), response capture and structural checks.
* ``validate``    checks the single tool call: arguments, required-source order, finish selection,
                  guideline question screen. Correctable ``ValueError``s route to ``correct``.
* ``correct``     sends the error back to the model and spends one phase correction.
* ``search``      runs the patient / guideline tool and records the trace.
* ``finish``      stores the selected reference ids and ends the run.
* ``turn_cap``    the response cap (max_searches + 4) ran out without a valid finish.

By default the system prompt comes from ``LangGraph/prompts.py`` (``PROMPT_VERSION``). Pass
``system_prompt="original"`` to send the original module's prompt instead; then both
implementations send byte-identical requests (the parity tests use this). Tool schemas and
finish-argument checks are always shared with the original module. The model is
called through the raw OpenAI client (not ``langchain_openai.ChatOpenAI``) for the same reason:
the runner's ``on_response`` callback persists provider responses and usage exactly as before.

Exceptions raised by tools, callbacks or the client propagate out of ``graph.invoke`` unchanged:
an infrastructure failure must fail the component, not silently produce an empty evidence set.
"""
from dataclasses import dataclass
import json
from pathlib import Path
import sys
from typing import Any, Callable, TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.runtime import Runtime

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.med_copilot_agent import (  # noqa: E402  (shared prompts/schemas keep runs comparable)
    FINISH_TOOL, GUIDELINE_TOOL, PATIENT_TOOL, RetrievalAgentError,
    _ARG_NAME, _TRACE_OUTPUT_LIMIT, _assistant_dict, _finish_arguments, _tool_specs, _usage,
    build_system_prompt as original_system_prompt,
)
from LangGraph.prompts import PROMPT_VERSION, build_system_prompt as langgraph_system_prompt  # noqa: E402

__all__ = ["run_retrieval_agent", "RetrievalAgentError", "build_retrieval_graph",
           "PATIENT_TOOL", "GUIDELINE_TOOL", "FINISH_TOOL", "PROMPT_VERSION", "SYSTEM_PROMPTS"]

CORRECTION_LIMITS = {"search": 2, "finish": 1}
SYSTEM_PROMPTS = {"langgraph": langgraph_system_prompt, "original": original_system_prompt}


# --------------------------------------------------------------------------------------------
# State and runtime context
# --------------------------------------------------------------------------------------------
class AgentState(TypedDict, total=False):
    messages: list[dict]            # Chat transcript sent to the model on every turn.
    turn: int                       # Model responses requested so far (1-based once started).
    phase: str                      # "search" or "finish": which correction allowance applies.
    required: str | None            # Enabled source not yet searched, in fixed order.
    searched: list[str]             # Sources searched at least once.
    pending_errors: list[tuple]     # (code, phase) corrections awaiting a successful call.
    corrections_used: dict          # {"search": n, "finish": n}
    response_id: str | None         # Latest provider response id, for diagnostics.
    calls: list[dict]               # Latest tool calls as {"id", "name", "arguments"}.
    truncated: bool                 # Latest response hit the length limit.
    decision: dict | None           # validate's routing decision for the latest call.
    # Fields of the returned outcome (same keys as the original implementation).
    patient_ref: str | None
    guideline_refs: list[str]
    searches: int
    finished: bool
    stop_reason: str | None
    trace: list[dict]
    usage: list[dict | None]


@dataclass(frozen=True)
class AgentContext:
    """Per-run dependencies. Not part of graph state: they are clients and callables."""

    client: Any
    tools: dict[str, Callable[[str], Any]]
    model: str
    specs: list[dict]
    enabled: frozenset[str]
    max_searches: int
    temperature: float
    use_patients: bool
    use_guidelines: bool
    on_response: Callable | None = None
    validate_selection: Callable | None = None
    on_diagnostic: Callable | None = None
    validate_guideline_question: Callable | None = None

    @property
    def cap(self):
        return self.max_searches + 4


_OUTCOME_KEYS = ("patient_ref", "guideline_refs", "searches", "finished", "stop_reason", "trace", "usage")


def _outcome(state, **override):
    """The public result dict, built from state (lists copied so callers cannot alter state)."""
    out = {key: state[key] for key in _OUTCOME_KEYS}
    out["guideline_refs"], out["trace"], out["usage"] = (
        list(out["guideline_refs"]), list(out["trace"]), list(out["usage"]))
    out.update(override)
    return out


def _diagnose(ctx, state, code, message, substage, action, error_type="ValueError",
              error_phase=None, out=None, calls=None):
    if ctx.on_diagnostic is None:
        return
    calls = state.get("calls", []) if calls is None else calls
    corrections = state["corrections_used"]
    ctx.on_diagnostic({"turn": state["turn"], "searches": state["searches"], "substage": substage,
                       "code": code, "error_type": error_type, "message": message,
                       "action": action, "correction_used": any(corrections.values()),
                       "phase": error_phase or state["phase"], "corrections_used": dict(corrections),
                       "response_id": state.get("response_id"),
                       "calls": [{"tool": c["name"], "call_id": c["id"], "arguments": c["arguments"]}
                                 for c in calls]},
                      out if out is not None else _outcome(state))


def _exit(ctx, state, stop_reason, code, message, substage, error_type):
    """Record a terminal diagnostic and the outcome's stop_reason; caller raises."""
    out = _outcome(state, stop_reason=stop_reason)
    _diagnose(ctx, state, code, message, substage, "exit", error_type, out=out)
    return out


def _recovered(ctx, state):
    for code, error_phase in state["pending_errors"]:
        _diagnose(ctx, state, code, "Agent correction accepted", "response_validation",
                  "recovered", error_phase=error_phase)


# --------------------------------------------------------------------------------------------
# Nodes
# --------------------------------------------------------------------------------------------
def call_model(state: AgentState, runtime: Runtime[AgentContext]):
    """Request one response, forcing a tool when a source is still required or budget is spent."""
    ctx = runtime.context
    turn = state["turn"] + 1
    required = next((n for n in (PATIENT_TOOL, GUIDELINE_TOOL)
                     if n in ctx.enabled - set(state["searched"])), None)
    forced = FINISH_TOOL if state["searches"] >= ctx.max_searches else required
    choice = {"type": "function", "function": {"name": forced}} if forced else "required"
    phase = state["pending_errors"][-1][1] if state["pending_errors"] else "search"
    if forced == FINISH_TOOL:
        phase = "finish"
    view = {**state, "turn": turn, "phase": phase, "response_id": None, "calls": []}

    try:
        resp = ctx.client.chat.completions.create(
            model=ctx.model, messages=state["messages"], tools=ctx.specs, tool_choice=choice,
            temperature=ctx.temperature, parallel_tool_calls=False)
    except Exception as exc:
        _exit(ctx, view, "api_error", "api_error", str(exc), "agent_request", type(exc).__name__)
        raise
    if ctx.on_response is not None:
        ctx.on_response(resp)
    view["usage"] = [*state["usage"], _usage(resp)]
    view["response_id"] = getattr(resp, "id", None)

    try:
        response_choice = resp.choices[0]
        msg = response_choice.message
        candidate_calls = [] if msg.tool_calls is None else msg.tool_calls
        # Only replay structurally valid messages. Bad JSON inside an argument string is
        # correctable, but missing/duplicate call IDs cannot be replayed safely.
        if (msg.content is not None and not isinstance(msg.content, str)
                or not isinstance(candidate_calls, list)
                or any(not isinstance(c.id, str) or not c.id
                       or not isinstance(c.function.name, str)
                       or not isinstance(c.function.arguments, str) for c in candidate_calls)
                or len({c.id for c in candidate_calls}) != len(candidate_calls)):
            raise ValueError("Malformed agent response or tool-call structure")
    except (AttributeError, IndexError, TypeError, ValueError) as exc:
        _exit(ctx, view, "malformed_response", "malformed_response", str(exc),
              "response_validation", type(exc).__name__)
        raise
    view["calls"] = [{"id": c.id, "name": c.function.name, "arguments": c.function.arguments}
                     for c in candidate_calls]

    if getattr(msg, "refusal", None) or getattr(response_choice, "finish_reason", None) == "content_filter":
        message = getattr(msg, "refusal", None) or "Agent response blocked by content filtering"
        out = _exit(ctx, view, "refusal", "refusal", message, "response_validation", "RetrievalAgentError")
        raise RetrievalAgentError(message, out)

    names = [c["name"] for c in view["calls"]]
    if any(n in _ARG_NAME for n in names):
        phase = "search"  # Search errors never consume the reserved finish correction.
    elif names and all(n == FINISH_TOOL for n in names):
        phase = "search" if ctx.enabled - set(state["searched"]) else "finish"
    return {"turn": turn, "required": required, "phase": phase,
            "messages": [*state["messages"], _assistant_dict(msg)],
            "usage": view["usage"], "response_id": view["response_id"], "calls": view["calls"],
            "truncated": getattr(response_choice, "finish_reason", None) == "length"}


def validate(state: AgentState, runtime: Runtime[AgentContext]):
    """Decide what the latest response means: search, finish, correct, or fail."""
    ctx = runtime.context
    calls, enabled, searched = state["calls"], ctx.enabled, set(state["searched"])
    code, substage = "invalid_response", "response_validation"
    try:
        if state.get("truncated"):
            code = "truncated_response"
            raise ValueError("Response was truncated. Return one complete, concise tool call.")
        if len(calls) != 1:
            code = "multiple_tool_calls" if calls else "missing_tool_call"
            raise ValueError("Call exactly ONE tool, then read its result before the next call."
                             if calls else "A text reply does not complete selection. Call one enabled tool.")
        call = calls[0]
        name, substage, code = call["name"], "argument_validation", "invalid_arguments"
        try:
            args = json.loads(call["arguments"])
            if not isinstance(args, dict):
                raise ValueError
        except ValueError:
            args = None
        if name == FINISH_TOOL:
            code, substage = "invalid_finish", "finish_validation"
            if enabled - searched:
                raise ValueError("Search every enabled source and read its results before finish.")
            if ctx.validate_selection is not None:
                ctx.validate_selection(args, ctx.max_searches - state["searches"])
            ref, refs = _finish_arguments(args, ctx.use_patients, ctx.use_guidelines)
            return {"decision": {"kind": "finish", "call_id": call["id"], "patient_ref": ref,
                                 "guideline_refs": refs}}
        if name not in enabled:
            code = "unknown_tool"
            raise ValueError(f"Unknown or disabled tool: {name}. Call an enabled tool.")
        if args is None or not isinstance(args.get(_ARG_NAME[name]), str) or not args[_ARG_NAME[name]].strip():
            raise ValueError(f"{name} needs a non-empty '{_ARG_NAME[name]}' string.")
        if state["searches"] >= ctx.max_searches:
            code = "search_budget_exhausted"
            raise ValueError("Search budget exhausted. Call finish with returned references.")
        if state["required"] is not None and name != state["required"]:
            code = "required_source"
            raise ValueError(f"Call {state['required']} first so every required source fits in the search budget.")
        if name == GUIDELINE_TOOL and ctx.validate_guideline_question is not None:
            code, substage = "invalid_guideline_question", "query_validation"
            ctx.validate_guideline_question(args["question"].strip())
        return {"decision": {"kind": "search", "call_id": call["id"], "tool": name,
                             "input": args[_ARG_NAME[name]].strip()}}
    except ValueError as exc:
        phase, used = state["phase"], state["corrections_used"]
        retry = used[phase] < CORRECTION_LIMITS[phase] and state["turn"] < ctx.cap
        if not retry:
            stop = "turn_cap" if state["turn"] == ctx.cap else "validation_error"
            out = _exit(ctx, state, stop, code, str(exc), substage, type(exc).__name__)
            raise RetrievalAgentError(str(exc), out) from exc
        _diagnose(ctx, state, code, str(exc), substage, "retry", type(exc).__name__)
        return {"decision": {"kind": "correct", "code": code, "message": str(exc)}}
    except Exception as exc:
        _exit(ctx, state, "evidence_error", "evidence_error", str(exc), substage, type(exc).__name__)
        raise


def correct(state: AgentState, runtime: Runtime[AgentContext]):
    """Return the validation error to the model and spend one correction for this phase."""
    phase, decision = state["phase"], state["decision"]
    used = {**state["corrections_used"], phase: state["corrections_used"][phase] + 1}
    feedback = (f"Error: {decision['message']} Retry this {phase}-phase decision. Corrections remaining: "
                f"search={CORRECTION_LIMITS['search'] - used['search']}, "
                f"finish={CORRECTION_LIMITS['finish'] - used['finish']}.")
    if state["calls"]:
        replies = [{"role": "tool", "tool_call_id": c["id"], "content": feedback} for c in state["calls"]]
    else:
        replies = [{"role": "user", "content": feedback}]
    return {"corrections_used": used, "messages": [*state["messages"], *replies],
            "pending_errors": [*state["pending_errors"], (decision["code"], phase)]}


def search(state: AgentState, runtime: Runtime[AgentContext]):
    """Run one patient or guideline search; tools register their own reference ids."""
    ctx, decision = runtime.context, state["decision"]
    searches = state["searches"] + 1
    view = {**state, "searches": searches}
    try:
        # The agent selects the full evidence used in the final prompt, so the tool reply is not
        # truncated for the model; only the saved trace is shortened.
        reply = str(ctx.tools[decision["tool"]](decision["input"]))   # tool errors propagate
    except Exception as exc:
        _exit(ctx, view, "tool_error", "tool_error", str(exc), "tool_execution", type(exc).__name__)
        raise
    view["trace"] = [*state["trace"], {"search": searches, "tool": decision["tool"],
                                       "input": decision["input"], "output": reply[:_TRACE_OUTPUT_LIMIT]}]
    view["searched"] = sorted({*state["searched"], decision["tool"]})
    if searches == ctx.max_searches and ctx.validate_selection is not None:
        try:
            ctx.validate_selection(None, 0)
        except Exception as exc:
            _exit(ctx, view, "evidence_error", "evidence_error", str(exc), "evidence_availability",
                  type(exc).__name__)
            raise
    _recovered(ctx, view)
    return {"searches": searches, "trace": view["trace"], "searched": view["searched"],
            "pending_errors": [],
            "messages": [*state["messages"],
                         {"role": "tool", "tool_call_id": decision["call_id"], "content": reply}]}


def finish(state: AgentState, runtime: Runtime[AgentContext]):
    """Accept the validated selection."""
    decision = state["decision"]
    view = {**state, "patient_ref": decision["patient_ref"], "guideline_refs": decision["guideline_refs"],
            "finished": True, "stop_reason": "finish"}
    _recovered(runtime.context, view)
    return {"patient_ref": view["patient_ref"], "guideline_refs": view["guideline_refs"],
            "finished": True, "stop_reason": "finish", "pending_errors": [],
            "messages": [*state["messages"],
                         {"role": "tool", "tool_call_id": decision["call_id"], "content": "ok"}]}


def turn_cap(state: AgentState, runtime: Runtime[AgentContext]):
    """The response cap ran out after a successful search and before any valid finish."""
    message = "Agent response cap exhausted"
    out = _exit(runtime.context, state, "turn_cap", "turn_cap", message, "response_validation",
                "RetrievalAgentError")
    raise RetrievalAgentError("Retrieval agent did not call a valid finish before the turn limit", out)


# --------------------------------------------------------------------------------------------
# Routing and graph
# --------------------------------------------------------------------------------------------
def route_decision(state: AgentState):
    return state["decision"]["kind"]   # "search" | "finish" | "correct"


def route_after_search(state: AgentState, runtime: Runtime[AgentContext]):
    return "turn_cap" if state["turn"] >= runtime.context.cap else "call_model"


def build_retrieval_graph():
    """Compile the agent graph. It is stateless across runs; per-run inputs go in the context."""
    graph = StateGraph(AgentState, context_schema=AgentContext)
    for node in (call_model, validate, correct, search, finish, turn_cap):
        graph.add_node(node.__name__, node)
    graph.add_edge(START, "call_model")
    graph.add_edge("call_model", "validate")
    graph.add_conditional_edges("validate", route_decision, ["search", "finish", "correct"])
    graph.add_edge("correct", "call_model")
    graph.add_conditional_edges("search", route_after_search, {"call_model": "call_model", "turn_cap": "turn_cap"})
    graph.add_edge("finish", END)
    return graph.compile()


RETRIEVAL_GRAPH = build_retrieval_graph()


def run_retrieval_agent(client, s_o, tools, *, model, max_searches=4, temperature=0.0,
                        use_patients=True, use_guidelines=True, allow_diagnosis_terms=False,
                        on_response=None, validate_selection=None, on_diagnostic=None,
                        guideline_byte_budget=None, validate_guideline_question=None,
                        system_prompt="langgraph"):
    """Run the LangGraph retrieval agent. Same contract as scripts.med_copilot_agent.run_retrieval_agent.

    system_prompt: "langgraph" (LangGraph/prompts.py, the default) or "original" (the prompt from
                   scripts/med_copilot_agent.py, for request-level parity with that implementation).

    tools: {"search_similar_patients": f(query)->str, "search_guidelines": f(question)->str}; each
           returns the text shown to the agent and registers its own reference ids ([P1], [G1], ...).
    Returns {"patient_ref", "guideline_refs", "searches", "finished", "stop_reason", "trace", "usage"}
    only after a valid finish call. Any unfinished run raises RetrievalAgentError with the partial
    outcome, or re-raises the client/tool/callback exception that stopped it.
    """
    if system_prompt not in SYSTEM_PROMPTS:
        raise ValueError(f"system_prompt must be one of {sorted(SYSTEM_PROMPTS)}, not {system_prompt!r}")
    if not (use_patients or use_guidelines):
        raise ValueError("agent needs at least one search tool")
    if type(max_searches) is not int or max_searches < 1:
        raise ValueError("max_searches must be a positive integer")
    if guideline_byte_budget is not None and (type(guideline_byte_budget) is not int or guideline_byte_budget < 1):
        raise ValueError("guideline_byte_budget must be a positive integer")
    enabled = frozenset(n for n, on in ((PATIENT_TOOL, use_patients), (GUIDELINE_TOOL, use_guidelines)) if on)
    if max_searches < len(enabled):
        raise ValueError("max_searches must allow at least one search of every enabled source")
    missing = enabled - set(tools)
    if missing:
        raise ValueError(f"missing tool callables: {sorted(missing)}")

    context = AgentContext(
        client=client, tools=tools, model=model,
        specs=_tool_specs(use_patients, use_guidelines, guideline_byte_budget),
        enabled=enabled, max_searches=max_searches, temperature=temperature,
        use_patients=use_patients, use_guidelines=use_guidelines, on_response=on_response,
        validate_selection=validate_selection, on_diagnostic=on_diagnostic,
        validate_guideline_question=validate_guideline_question,
    )
    initial = {
        "messages": [{"role": "system", "content": SYSTEM_PROMPTS[system_prompt](
                         max_searches, use_patients, use_guidelines, allow_diagnosis_terms, guideline_byte_budget)},
                     {"role": "user", "content": s_o}],
        "turn": 0, "phase": "search", "required": None, "searched": [], "pending_errors": [],
        "corrections_used": {"search": 0, "finish": 0}, "response_id": None, "calls": [],
        "decision": None, "truncated": False,
        "patient_ref": None, "guideline_refs": [], "searches": 0, "finished": False,
        "stop_reason": None, "trace": [], "usage": [],
    }
    # Each turn visits at most three nodes (call_model, validate, correct|search); leave headroom.
    final = RETRIEVAL_GRAPH.invoke(initial, context=context,
                                   config={"recursion_limit": 3 * context.cap + 10})
    return _outcome(final)
