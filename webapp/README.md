# MED-COPILOT web UI (LangGraph agentic pipeline)

A local web page for running one patient note, or a small uploaded batch, through the
agentic pipeline. The page shows the LangGraph agent's evidence trail and the final
ranked conditions and plans.

```bash
agentic-ai/bin/python webapp/server.py          # then open http://127.0.0.1:8765
```

The models load in the background (about 30–60 s). The status label in the header
changes to **Pipeline ready** when loading finishes.

## What you can do

- **Paste a note:** enter Subjective and Objective text, or pick a test patient from
  `experiments/input/test_so.jsonl`.
- **Upload a file:** `.jsonl` (one record per line) or `.json` (an object, a list, or
  `{"patients": [...]}`). Each record needs `subjective` and `objective`; `id` is
  optional. The limit is 20 records per upload.
- **Choose variants and models:** the three agentic variants (`agentic_patient_retrieval`,
  `agentic_guidelines` and `agentic_both`) and the models listed in `selected_models` in
  `experiments/configs/experiment.yaml`. Ollama models are only enabled when their
  server responds.
- **Results:** for each variant you see the three ranked conditions and plans from each
  model, then the agent's searches (query, tool output, which references it selected),
  any corrections it made, its token usage, the selected evidence and the exact final
  prompt. **Download full JSON** gives you the complete result record, in the same
  shape as one line of `results.jsonl`.

## How it works

`webapp/pipeline.py` imports the existing pipeline in the server process and does not
change any of it:

1. It sets `MEDCOPILOT_AGENT_BACKEND=langgraph` before importing
   `scripts/experiment_runtime/preparation.py`, so the agent used is
   `LangGraph/retrieval_graph.py`. Each result records this as
   `capture.agent_backend: "langgraph"`.
2. It loads the encoder (before FAISS, as the experiment worker does), the hybrid
   retriever, the reranker and the GraphRAG tables once, at startup.
3. For each request, `EvidencePreparer.prepare()` runs the agent and builds the exact
   final prompts. `AssessmentPlanModels.generate_one()` then produces the ranked
   conditions and plans.

Progress messages come from wrappers around the patient-search and guideline-search
functions and from the preparer's checkpoint callback.

## Why it doesn't affect the experiments

| Concern | How it is handled |
|---|---|
| Pipeline code | Nothing outside `webapp/` is modified. |
| Analysis inputs | Nothing is written to `experiments/output/`. Results go to `webapp/runs/` (gitignored). |
| Configs | `experiments/configs/*.yaml` are only read. Per-selection copies are written to `webapp/runtime/` (gitignored). |
| Concurrency | The pipeline uses `chdir`, which affects the whole process, so a single worker thread runs one request at a time. Other requests wait in a queue (at most 50). |
| Dependencies | Python standard library only. Nothing new is installed. |
| Exposure | The server binds to `127.0.0.1` by default. POST requests from other web origins are refused, and API keys are removed from error messages and saved files. |

**Don't run it while `run_experiments.py` is running.** Both load the encoder and
models, and memory is shared on one machine.

## Options

```bash
agentic-ai/bin/python webapp/server.py --port 9000
agentic-ai/bin/python webapp/server.py --ollama-base http://127.0.0.1:11434/v1   # use the normal Ollama server
agentic-ai/bin/python webapp/server.py --config experiments/configs/experiment.yaml --threads 4
```

By default the Ollama models point at `127.0.0.1:11435`. That server only runs while
`run_experiments.py` manages it, so use `--ollama-base` to point them at your usual
Ollama server.

`OPENAI_API_KEY` (from `.env`) is required. The agent, the guideline search and the
patient keyword extraction all call OpenAI, so use synthetic notes only.

## Tests

The tests run offline. They use a stand-in pipeline and make no model or API calls.

```bash
agentic-ai/bin/python webapp/tests/test_webapp.py
```

## API

| Method | Path | Purpose |
|---|---|---|
| GET | `/api/status` | Loading state, variants, models and whether each model is reachable |
| GET | `/api/sample` | The first 8 test patients |
| POST | `/api/jobs` | `{"patients": [...], "variants": [...], "models": [...]}` → `{"jobs": [ids]}` |
| GET | `/api/jobs` | All requests (without results) |
| GET | `/api/jobs/<id>` | Status, progress log and summarized result |
| GET | `/api/jobs/<id>/raw` | Full result JSON (as a download) |
