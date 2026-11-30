"""Offline LangGraph agent checks: python LangGraph/tests/test_retrieval_graph.py

1. Parity: every regression in tests/test_med_copilot_agent.py is re-run against the LangGraph
   implementation (the original suite's run_retrieval_agent is swapped for the graph version).
2. Equivalence: both implementations send identical requests and return identical outcomes and
   diagnostics for the same scripted model replies.
3. Graph shape: the compiled graph has the documented nodes and edges.
4. LangGraph prompt: the default system prompt is LangGraph/prompts.py and adapts to the settings.

Parity and equivalence pin system_prompt="original"; only the system prompt differs by default.
"""
from copy import deepcopy
from functools import partial
import importlib
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from LangGraph import retrieval_graph as lg  # noqa: E402
from scripts import med_copilot_agent as original  # noqa: E402

suite = importlib.import_module("tests.test_med_copilot_agent")
P, G, F, msg, FakeClient, tools = suite.P, suite.G, suite.F, suite.msg, suite.FakeClient, suite.tools


def parity_tests():
    """Rebind the original suite to the LangGraph agent, then yield its tests."""
    suite.run_retrieval_agent = partial(lg.run_retrieval_agent, system_prompt="original")
    assert suite.RetrievalAgentError is lg.RetrievalAgentError  # same class: runtime excepts still match
    return [(name, fn) for name, fn in vars(suite).items() if name.startswith("test_")]


def _record(impl, script, **kwargs):
    client, events = FakeClient(deepcopy(script)), []
    options = {"model": "m", "on_diagnostic": lambda e, o: events.append((deepcopy(e), deepcopy(o))), **kwargs}
    try:
        result = ("ok", impl(client, "Subjective: cough\nObjective: O2 98%", tools(), **options))
    except Exception as exc:  # compare the failure itself, not just that one happened
        result = (type(exc).__name__, str(exc), deepcopy(getattr(exc, "outcome", None)))
    return result, client.requests, events


def test_same_requests_outcomes_and_diagnostics_as_original():
    scripts = [
        # both sources, one correction for an out-of-order source, then a valid finish
        ([msg((G, {"question": "Which findings?"})), msg((P, {"query": "cough"})),
          msg((G, {"question": "Which tests?"})), msg((F, {"patient_ref": "P1", "guideline_refs": ["G1"]}))], {}),
        # text reply, multiple calls, then success
        ([msg(content="thinking"), msg((P, {"query": "a"}), (P, {"query": "b"})),
          msg((P, {"query": "cough"})), msg((F, {"patient_ref": "P1"}))], {"use_guidelines": False}),
        # finish correction exhausted
        ([msg((P, {"query": "cough"})), msg((F, {})), msg((F, {}))], {"use_guidelines": False}),
        # budget spent, forced finish
        ([msg((P, {"query": "a"})), msg((G, {"question": "q"})), msg((F, {"patient_ref": "P1", "guideline_refs": ["G1"]}))],
         {"max_searches": 2}),
        # provider failure
        ([RuntimeError("provider down")], {}),
    ]
    for script, kwargs in scripts:
        assert (_record(partial(lg.run_retrieval_agent, system_prompt="original"), script, **kwargs)
                == _record(original.run_retrieval_agent, script, **kwargs))


def test_default_system_prompt_is_langgraph_prompt_and_rest_of_request_is_unchanged():
    script = [msg((P, {"query": "cough"})), msg((G, {"question": "Which tests?"})),
              msg((F, {"patient_ref": "P1", "guideline_refs": ["G1"]}))]
    (ours, ours_requests, _), (theirs, theirs_requests, _) = (
        _record(lg.run_retrieval_agent, script), _record(original.run_retrieval_agent, script))
    assert ours == theirs
    expected = lg.SYSTEM_PROMPTS["langgraph"](4, True, True)
    for mine, other in zip(ours_requests, theirs_requests, strict=True):
        assert mine["messages"][0] == {"role": "system", "content": expected}
        assert mine["messages"][0] != other["messages"][0]
        assert {**mine, "messages": mine["messages"][1:]} == {**other, "messages": other["messages"][1:]}


def test_langgraph_prompt_sections_follow_settings():
    from LangGraph.prompts import build_system_prompt
    both = build_system_prompt(3, True, True, guideline_byte_budget=4117)
    assert "search_similar_patients first, then search_guidelines" in both
    assert "at most 3 searches" in both and "4117" in both and "evidence_bytes" in both
    assert "2 x (number of selected answers - 1)" in both and "DIAGNOSIS TERMS" in both
    patients = build_system_prompt(1, True, False, allow_diagnosis_terms=True)
    assert "GUIDELINE" not in patients and "guideline_refs" not in patients
    assert "DIAGNOSIS TERMS" not in patients and "at most 1 search in total" in patients
    guidelines = build_system_prompt(2, False, True)
    assert "SIMILAR-PATIENT" not in guidelines and "patient_ref" not in guidelines
    assert "BYTE BUDGET" not in guidelines
    assert "sees ONLY your question" in guidelines


def test_unknown_system_prompt_is_rejected():
    try:
        lg.run_retrieval_agent(FakeClient([]), "S/O", tools(), model="m", system_prompt="nope")
    except ValueError as exc:
        assert "system_prompt" in str(exc)
    else:
        raise AssertionError("unknown system_prompt accepted")


def test_graph_has_documented_nodes_and_edges():
    graph = lg.RETRIEVAL_GRAPH.get_graph()
    assert set(graph.nodes) == {"__start__", "__end__", "call_model", "validate", "correct",
                                "search", "finish", "turn_cap"}
    edges = {(e.source, e.target) for e in graph.edges}
    assert {("__start__", "call_model"), ("call_model", "validate"), ("validate", "search"),
            ("validate", "finish"), ("validate", "correct"), ("correct", "call_model"),
            ("search", "call_model"), ("search", "turn_cap"), ("finish", "__end__")} <= edges


def test_tool_exceptions_escape_the_graph_unwrapped():
    class Boom(Exception):
        pass

    def broken(_query):
        raise Boom("index offline")

    try:
        lg.run_retrieval_agent(FakeClient([msg((P, {"query": "cough"}))]), "S/O", {P: broken},
                               model="m", use_guidelines=False)
    except Boom as exc:
        assert str(exc) == "index offline"
    else:
        raise AssertionError("tool failure was swallowed")


def test_compiled_graph_is_reusable_across_runs():
    for _ in range(3):
        out = lg.run_retrieval_agent(FakeClient([msg((P, {"query": "c"})), msg((F, {"patient_ref": "P1"}))]),
                                     "S/O", tools(), model="m", use_guidelines=False)
        assert out["searches"] == 1 and out["trace"][0]["search"] == 1


if __name__ == "__main__":
    tests = parity_tests() + [(n, f) for n, f in list(globals().items()) if n.startswith("test_")]
    for name, fn in tests:
        fn()
        print("ok", name)
    print(f"Passed {len(tests)} tests")
