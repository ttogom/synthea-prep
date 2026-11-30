# MED-COPILOT agentic retrieval — LangGraph implementation

This folder reimplements the agentic evidence-retrieval loop from
[`scripts/med_copilot_agent.py`](../scripts/med_copilot_agent.py) as a
[LangGraph](https://langchain-ai.github.io/langgraph/) `StateGraph`. It
drives the same agentic variants (`agentic_patient_retrieval`, `agentic_guidelines`,
`agentic_both`) with the same rules, tools and validation. Two things differ: an explicit graph
replaces the hand-written `for turn in range(...)` loop, and by default the agent gets its own
system prompt ([`prompts.py`](prompts.py)).

| File | Purpose |
|---|---|
| [`retrieval_graph.py`](retrieval_graph.py) | Graph nodes, routing, and `run_retrieval_agent()` (drop-in replacement) |
| [`prompts.py`](prompts.py) | The LangGraph agent's system prompt (`build_system_prompt`, `PROMPT_VERSION`) |
| [`tests/test_retrieval_graph.py`](tests/test_retrieval_graph.py) | Parity tests against the original implementation |
| [`requirements.txt`](requirements.txt) | Extra dependencies (`langgraph`) |

## Graph

```mermaid
graph TD;
    __start__([start]) --> call_model;
    call_model --> validate;
    validate -.->|valid search| search;
    validate -.->|valid finish| finish;
    validate -.->|correctable error| correct;
    correct --> call_model;
    search -.->|turns left| call_model;
    search -.->|response cap reached| turn_cap;
    finish --> __end__([end]);
    turn_cap --> __end__;
```

| Node | Does |
|---|---|
| `call_model` | One OpenAI chat-completions request. Forces `tool_choice` when a source hasn't been searched yet or the search budget is spent. Captures the response (`on_response`) and checks its structure. Stops on refusals or content filtering. |
| `validate` | Checks the single tool call: arguments, required-source order, search budget, guideline-question screen, and finish selection (`validate_selection`). Correctable `ValueError`s route to `correct` while that phase has corrections left. Otherwise it raises `RetrievalAgentError`. |
| `correct` | Returns the error to the model as tool/user feedback and spends one correction (2 for the search phase, 1 for the finish phase). |
| `search` | Runs `search_similar_patients` or `search_guidelines` and records the trace. When the budget is spent, it checks that evidence exists. |
| `finish` | Stores the selected `patient_ref` / `guideline_refs` and ends the run. |
| `turn_cap` | Raises when `max_searches + 4` responses ran out without a valid finish. |

**State:** the chat transcript, turn/search counters, correction allowances, pending
errors, and the outcome fields (`patient_ref`, `guideline_refs`, `searches`, `finished`,
`stop_reason`, `trace`, `usage`).

**Runtime context** (LangGraph `context_schema`): the OpenAI client, tool callables, the
runner's callbacks, and per-run settings. These aren't serializable state, so they're
passed per invocation, and one compiled graph is reused for every patient.

## System prompt

`run_retrieval_agent(..., system_prompt="langgraph")` is the default. It uses
[`prompts.py`](prompts.py), which asks for the same behavior the graph enforces but splits it
into sections (ROLE, WORKFLOW, SIMILAR-PATIENT SEARCH, GUIDELINE SEARCH, GUIDELINE BYTE
BUDGET, DIAGNOSIS TERMS, FINISH REQUIREMENTS, ERRORS). A section is included only when its
setting is enabled. The byte-budget section gives the formula
`sum(evidence_bytes) + 2 × (n − 1)`, to target the known `agentic_both` failure where
selections go over budget.

`system_prompt="original"` sends `scripts/med_copilot_agent.build_system_prompt` instead. The
requests are then byte-identical to the original implementation; the parity tests use this.
Only the system message changes. Tool schemas and descriptions (`_tool_specs`) are always
shared. When you edit `prompts.py`, bump `PROMPT_VERSION`.

## Design choices that keep results comparable

- **Same tool schemas and checks.** `_tool_specs` and `_finish_arguments` are imported from
  the original module. With `system_prompt="original"`, both implementations send
  byte-identical requests.
- **Raw OpenAI client, not `ChatOpenAI`.** The runner's `on_response` callback stores the
  raw provider response and token usage, and LangChain message conversion would change that.
  LangGraph handles orchestration only.
- **Same contract.** Same signature, return dict, diagnostic events (`on_diagnostic`) and
  the same `RetrievalAgentError` class (re-exported), so existing `except` clauses in
  `scripts/experiment_runtime/preparation.py` keep working.
- **Failures propagate.** Client, tool and callback exceptions escape `graph.invoke`
  unchanged. A broken index fails the component and never yields an empty evidence set.

## Usage

```python
from LangGraph.retrieval_graph import run_retrieval_agent, PATIENT_TOOL, GUIDELINE_TOOL

outcome = run_retrieval_agent(
    client, s_o,
    {PATIENT_TOOL: search_patients, GUIDELINE_TOOL: search_guidelines},
    model="gpt-4o-mini", max_searches=4, use_patients=True, use_guidelines=True,
)
outcome["patient_ref"], outcome["guideline_refs"], outcome["trace"]
```

## Setup and tests

```bash
agentic-ai/bin/pip install -r LangGraph/requirements.txt
agentic-ai/bin/python LangGraph/tests/test_retrieval_graph.py
```

The test file:

1. re-runs all 32 regressions in `tests/test_med_copilot_agent.py` against the graph (with
   `system_prompt="original"`),
2. checks that both implementations produce identical requests, outcomes and diagnostics
   for the same scripted model replies (with `system_prompt="original"`), and that by default
   only the system message differs,
3. checks that the LangGraph prompt's sections follow the settings,
4. checks the graph's shape, that tool exceptions propagate, and that the compiled graph
   can be reused.

The runtime's preparation suite (`tests/test_med_copilot_preparation.py`, 52 tests) also
passes with `preparation.run_retrieval_agent` swapped for this implementation.

## Running the full pipeline with the LangGraph agent

`scripts/experiment_runtime/preparation.py` has an opt-in switch. Workers inherit it:

```bash
MEDCOPILOT_AGENT_BACKEND=langgraph agentic-ai/bin/python run_experiments.py --config <config.yaml>
```

- Unset (or `original`) uses `scripts/med_copilot_agent.py`. The code path and saved
  output are unchanged. Any other value fails at startup.
- With `langgraph`, each agent component's capture records `"agent_backend": "langgraph"`
  and `"agent_prompt": "<PROMPT_VERSION>"`. The run uses the LangGraph prompt.
  The run's provenance still fingerprints `scripts/med_copilot_agent.py` (the registered
  implementation). To compare both agents inside one run, register separate `langgraph_*`
  variants instead (see
  [`adding_a_new_variant.md`](../med_copilot/docs/adding_a_new_variant.md)).

**Smoke test (2026-11-30, before the LangGraph prompt existed, so both runs used the original prompt):** 3 patients × 3 agentic variants × (`gpt_4o_mini`,
`ollama_gemma3_4b`), with `gpt_4o_mini` as plan judge, run with each backend. The results
were the same: 8/9 agent components finished, 16/18 final slots generated and judged. In
both runs `agentic_both` failed on the same hypertension patient by exceeding the
4,117-byte guideline budget twice. That is a known original-agent failure mode (122
`agentic_both` cases in the full run's `agentic_diagnostics.csv`).
