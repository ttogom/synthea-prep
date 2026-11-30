"""Run single patients through the LangGraph agentic MED-COPILOT pipeline, in process.

Nothing in the existing pipeline is modified. This module reuses
``EvidencePreparer`` (evidence + exact prompts) and ``AssessmentPlanModels``
(final ranked conditions and Plans) exactly as ``run_experiments.py`` workers do,
with ``MEDCOPILOT_AGENT_BACKEND=langgraph`` selecting ``LangGraph/retrieval_graph.py``.

Safety properties:
* One worker thread runs every pipeline call. The pipeline uses ``chdir`` (process
  global) and context variables, so requests are queued, never run concurrently.
* No run directory is written under ``experiments/output``; results stay in memory
  and are optionally saved to ``webapp/runs/``, which the analysis never reads.
* Runtime configs are written to ``webapp/runtime/``; ``experiments/configs`` is only read.
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field
import json
import os
from pathlib import Path
import queue
import re
import sys
import threading
import time
import traceback
import uuid

ROOT = Path(__file__).resolve().parents[1]
WEBAPP = Path(__file__).resolve().parent
RUNTIME = WEBAPP / "runtime"
RUNS = WEBAPP / "runs"

AGENTIC_VARIANTS = ("agentic_patient_retrieval", "agentic_guidelines", "agentic_both")
VARIANT_LABELS = {
    "agentic_patient_retrieval": "Agent: similar patients",
    "agentic_guidelines": "Agent: clinical guidelines",
    "agentic_both": "Agent: patients + guidelines",
}
SECRET_ENV = ("OPENAI_API_KEY", "GRAPHRAG_API_KEY", "HF_TOKEN", "HUGGING_FACE_HUB_TOKEN")
MAX_FIELD_CHARS = 20_000
MAX_QUEUE = 50
MAX_JOBS_KEPT = 200


# %% ------------------------------------------------------------------
# Input validation (shared by the server and tests; no heavy imports)
# ---------------------------------------------------------------------

def validate_patient(record, index=None):
    """Return a clean {id, subjective, objective} record or raise ValueError."""
    where = "" if index is None else f"Record {index}: "
    if not isinstance(record, dict):
        raise ValueError(f"{where}each patient must be a JSON object")
    clean = {}
    for name in ("subjective", "objective"):
        value = record.get(name)
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{where}'{name}' must be a non-empty string")
        if len(value) > MAX_FIELD_CHARS:
            raise ValueError(f"{where}'{name}' is longer than {MAX_FIELD_CHARS} characters")
        clean[name] = value.strip()
    patient_id = record.get("id")
    if patient_id is None or (isinstance(patient_id, str) and not patient_id.strip()):
        patient_id = f"web_{uuid.uuid4().hex[:10]}"
    if not isinstance(patient_id, str):
        raise ValueError(f"{where}'id' must be a string when given")
    if not re.fullmatch(r"[A-Za-z0-9_.:-]{1,120}", patient_id):
        raise ValueError(f"{where}'id' may only use letters, digits, '_', '-', '.', ':'")
    clean["id"] = patient_id
    return clean


def validate_selection(variants, models, available_models):
    if not isinstance(variants, list) or not variants:
        raise ValueError("Select at least one agentic variant")
    unknown = [v for v in variants if v not in AGENTIC_VARIANTS]
    if unknown:
        raise ValueError(f"Unknown variants: {', '.join(map(str, unknown))}")
    if not isinstance(models, list) or not models:
        raise ValueError("Select at least one model")
    unknown = [m for m in models if m not in available_models]
    if unknown:
        raise ValueError(f"Unknown models: {', '.join(map(str, unknown))}")
    # Stable order matches the experiment config order.
    return ([v for v in AGENTIC_VARIANTS if v in variants],
            [m for m in available_models if m in models])


def redact(text, secrets=None):
    secrets = [s for s in (secrets if secrets is not None else
                           [os.environ.get(n) for n in SECRET_ENV]) if s]
    text = str(text)
    for secret in sorted(set(secrets), key=len, reverse=True):
        text = text.replace(secret, "[REDACTED]")
    return text


# %% ------------------------------------------------------------------
# Result summary for the UI
# ---------------------------------------------------------------------

def summarize(raw, variant_components):
    """Compact, display-ready view of one pipeline result dict."""
    variants = []
    for name, output in raw.get("variants", {}).items():
        evidence = []
        for instance in variant_components.get(name, {}).values():
            component = raw["components"].get(instance, {})
            capture = component.get("capture") or {}
            agent = capture.get("agent") or {}
            usage = agent.get("usage") or []
            evidence.append({
                "component": instance,
                "status": component.get("status"),
                "error": component.get("error"),
                "backend": capture.get("agent_backend", "original"),
                "stop_reason": agent.get("stop_reason"),
                "searches": agent.get("searches"),
                "patient_ref": agent.get("patient_ref"),
                "guideline_refs": agent.get("guideline_refs") or [],
                "trace": agent.get("trace") or [],
                "screened_questions": agent.get("screened_questions") or [],
                "diagnostics": [{k: d.get(k) for k in ("turn", "code", "message", "action")}
                                for d in capture.get("agent_diagnostics") or []],
                "selected_reference_patient": capture.get("selected_reference_patient"),
                "patient_example": (component.get("outputs") or {}).get("example"),
                "guideline_text": (component.get("outputs") or {}).get("Key_info"),
                "agent_tokens": {
                    "prompt": sum((u or {}).get("prompt_tokens") or 0 for u in usage),
                    "completion": sum((u or {}).get("completion_tokens") or 0 for u in usage),
                    "calls": len(usage),
                },
            })
        models = []
        for model_id, slot in output.get("assessment_plans", {}).items():
            tokens = [(r or {}).get("token_usage") or {} for r in slot.get("model_responses") or []]
            models.append({
                "model": model_id,
                "status": slot.get("status"),
                "error": slot.get("error"),
                "predictions": slot.get("predictions"),
                "raw": None if slot.get("predictions") else slot.get("assessment_plan_raw"),
                "tokens": {"prompt": sum(t.get("prompt_tokens") or 0 for t in tokens),
                           "completion": sum(t.get("completion_tokens") or 0 for t in tokens)},
            })
        prompts = output.get("assessment_plan_prompts") or {}
        variants.append({
            "variant": name, "label": VARIANT_LABELS.get(name, name),
            "status": output.get("status"), "error": output.get("error"),
            "evidence": evidence, "models": models, "prompt": prompts.get("user"),
        })
    return {"id": raw.get("id"), "status": raw.get("status"), "variants": variants}


# %% ------------------------------------------------------------------
# Jobs and the single pipeline thread
# ---------------------------------------------------------------------

@dataclass
class Job:
    patient: dict
    variants: list
    models: list
    batch: str | None = None
    id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    status: str = "queued"          # queued | running | completed | failed
    stage: str = "Waiting in queue"
    log: list = field(default_factory=list)
    summary: dict | None = None
    raw: dict | None = None
    error: str | None = None
    created: float = field(default_factory=time.time)
    started: float | None = None
    finished: float | None = None

    def add_log(self, stage, message=""):
        self.stage = stage
        self.log.append({"t": round(time.time() - (self.started or self.created), 1),
                         "stage": stage, "message": redact(message)[:600]})

    def public(self, include_result=True):
        data = {
            "id": self.id, "batch": self.batch, "status": self.status, "stage": self.stage,
            "patient": self.patient, "variants": self.variants, "models": self.models,
            "log": self.log, "error": self.error, "created": self.created,
            "started": self.started, "finished": self.finished,
            "elapsed": round((self.finished or time.time()) - (self.started or time.time()), 1)
            if self.started else None,
        }
        if include_result:
            data["summary"] = self.summary
        return data


class JobQueue:
    """FIFO of jobs executed by exactly one background thread."""

    def __init__(self, service, *, save_dir=RUNS):
        self.service = service
        self.save_dir = save_dir
        self.jobs: dict[str, Job] = {}
        self.lock = threading.Lock()
        self.queue: queue.Queue[Job | None] = queue.Queue()
        self.thread = threading.Thread(target=self._loop, name="pipeline-worker", daemon=True)
        self.thread.start()

    def submit(self, patients, variants, models):
        with self.lock:
            pending = sum(job.status in ("queued", "running") for job in self.jobs.values())
            if pending + len(patients) > MAX_QUEUE:
                raise ValueError(f"Queue is full ({pending} pending; limit {MAX_QUEUE})")
            batch = uuid.uuid4().hex[:8] if len(patients) > 1 else None
            created = [Job(patient=p, variants=list(variants), models=list(models), batch=batch)
                       for p in patients]
            for job in created:
                self.jobs[job.id] = job
            self._trim()
        for job in created:
            self.queue.put(job)
        return created

    def get(self, job_id):
        with self.lock:
            return self.jobs.get(job_id)

    def list(self):
        with self.lock:
            return sorted(self.jobs.values(), key=lambda j: j.created, reverse=True)

    def position(self, job):
        with self.lock:
            queued = sorted((j for j in self.jobs.values() if j.status == "queued"), key=lambda j: j.created)
            return next((i + 1 for i, j in enumerate(queued) if j.id == job.id), None)

    def _trim(self):
        done = sorted((j for j in self.jobs.values() if j.status in ("completed", "failed")),
                      key=lambda j: j.created)
        for job in done[:max(0, len(self.jobs) - MAX_JOBS_KEPT)]:
            self.jobs.pop(job.id, None)

    def stop(self):
        self.queue.put(None)

    def _loop(self):
        while True:
            job = self.queue.get()
            if job is None:
                return
            job.status, job.started = "running", time.time()
            job.add_log("Starting")
            try:
                self.service.wait_ready(lambda message: job.add_log("Loading pipeline", message))
                raw = self.service.run(job.patient, job.variants, job.models, job.add_log)
                job.raw = raw
                job.summary = summarize(raw, self.service.variant_components(job.variants, job.models))
                job.status = "completed" if raw.get("status") == "completed" else "failed"
                if job.status == "failed":
                    job.error = "One or more variants or models did not complete; see details below."
                job.add_log("Finished", f"Status: {raw.get('status')}")
            except BaseException as exc:  # noqa: BLE001 — the worker thread must survive
                job.status = "failed"
                job.error = redact(f"{type(exc).__name__}: {exc}")
                job.add_log("Failed", job.error)
                traceback.print_exc()
                if not isinstance(exc, Exception):
                    raise
            finally:
                job.finished = time.time()
                self._save(job)

    def _save(self, job):
        if self.save_dir is None or job.raw is None:
            return
        try:
            self.save_dir.mkdir(parents=True, exist_ok=True)
            path = self.save_dir / f"{time.strftime('%Y%m%d_%H%M%S')}_{job.id}.json"
            path.write_text(redact(json.dumps({"job": job.public(include_result=False), "result": job.raw},
                                              ensure_ascii=False, indent=1, default=str)), encoding="utf-8")
        except OSError:
            traceback.print_exc()


# %% ------------------------------------------------------------------
# The real pipeline service
# ---------------------------------------------------------------------

class PipelineService:
    """Loads encoder/retriever/reranker once; builds cheap per-selection preparers."""

    def __init__(self, config_path=ROOT / "experiments/configs/experiment.yaml",
                 ollama_base=None, device="cpu", threads=2):
        import yaml  # project dependency

        self.source_config = Path(config_path)
        self.device, self.threads = device, threads
        self.ollama_base = ollama_base
        self._ready = threading.Event()
        self._load_error = None
        self.state = "not_started"
        self.state_message = ""
        self._preparers, self._models = {}, {}
        self._shared = {}

        base = yaml.safe_load(self.source_config.read_text(encoding="utf-8"))
        registry = yaml.safe_load(self.source_config.with_name("condition_plan_models.yaml").read_text(encoding="utf-8"))
        if ollama_base:
            # Ollama models point at the experiment-managed server (11435) by default; the
            # web app may target a different local server, in its own copy of the registry.
            for entry in registry["models"].values():
                if str(entry.get("api_base", "")).startswith("http://127.0.0.1:11435"):
                    entry["api_base"] = ollama_base.rstrip("/")
        self.base_config = base
        self.registry = registry["models"]
        self.available_models = list(base.get("selected_models") or [])
        RUNTIME.mkdir(parents=True, exist_ok=True)
        (RUNTIME / "condition_plan_models.yaml").write_text(
            "# Generated by webapp/pipeline.py from experiments/configs; do not edit.\n"
            + yaml.safe_dump({"models": registry["models"]}, sort_keys=False), encoding="utf-8")

    # ---- model catalogue -------------------------------------------------
    def model_info(self):
        info = []
        for model_id in self.available_models:
            entry = self.registry.get(model_id, {})
            endpoint = entry.get("api_base")
            info.append({"id": model_id, "model": entry.get("model"), "endpoint": endpoint,
                         "local": bool(endpoint), "reachable": self._reachable(endpoint) if endpoint else
                         bool(os.environ.get(entry.get("api_key_env") or "OPENAI_API_KEY"))})
        return info

    _reach_cache: dict = {}

    @classmethod
    def _reachable(cls, endpoint):
        from urllib.request import urlopen
        cached = cls._reach_cache.get(endpoint)
        if cached and time.time() - cached[1] < 15:
            return cached[0]
        try:
            with urlopen(endpoint.rstrip("/") + "/models", timeout=1.5) as response:
                ok = response.status == 200
        except Exception:
            ok = False
        cls._reach_cache[endpoint] = (ok, time.time())
        return ok

    # ---- loading -------------------------------------------------------------
    def start_loading(self):
        threading.Thread(target=self._load, name="pipeline-loader", daemon=True).start()

    def wait_ready(self, progress=None):
        if not self._ready.is_set() and progress:
            progress(self.state_message or "Waiting for models to load")
        self._ready.wait()
        if self._load_error is not None:
            raise RuntimeError(f"Pipeline failed to load: {self._load_error}")

    def _load(self):
        try:
            self.state, self.state_message = "loading", "Loading credentials"
            sys.path.insert(0, str(ROOT))
            sys.path.insert(0, str(ROOT / "med_copilot/upstream"))
            from dotenv import load_dotenv
            load_dotenv(ROOT / ".env", override=False)
            os.environ["MEDCOPILOT_AGENT_BACKEND"] = "langgraph"
            if not os.environ.get("OPENAI_API_KEY"):
                raise RuntimeError("OPENAI_API_KEY is not set (.env); the agent and guideline search need it")

            import torch
            from sentence_transformers import CrossEncoder, SentenceTransformer
            torch.set_num_threads(self.threads)
            # As in the experiment worker: initialize the encoder before FAISS is imported.
            self.state_message = f"Loading encoder {self.base_config['patient_embedding_model']}"
            encoder = SentenceTransformer(self.base_config["patient_embedding_model"], device=self.device)

            self.state_message = "Importing retrieval, GraphRAG and LangGraph agent"
            from scripts.med_copilot_retrieval import CrossEncoderReranker, HybridRetriever
            from graphrag.cli.query import run_local_search
            from scripts.experiment_runtime import preparation
            from scripts.experiment_runtime.preparation import EvidencePreparer
            if preparation.AGENT_BACKEND != "langgraph":
                raise RuntimeError("preparation.py was imported before the LangGraph backend was selected")

            def reranker_factory(model_name):
                if "reranker" not in self._shared:
                    reranker = CrossEncoderReranker.__new__(CrossEncoderReranker)
                    reranker.model = CrossEncoder(model_name, device=self.device)
                    self._shared["reranker"] = reranker
                return self._shared["reranker"]

            def retriever_factory(*args, **kwargs):
                if "retriever" not in self._shared:
                    retriever = HybridRetriever(*args, **kwargs)
                    original = retriever.search

                    def search(query, *a, **kw):
                        self._progress("Agent: searching similar patients", query)
                        return original(query, *a, **kw)
                    retriever.search = search
                    self._shared["retriever"] = retriever
                return self._shared["retriever"]

            def guideline_search(**kwargs):
                self._progress("Agent: searching guidelines (GraphRAG)", kwargs.get("query", ""))
                return run_local_search(**kwargs)

            self._factories = dict(encoder=encoder, retriever_factory=retriever_factory,
                                   reranker_factory=reranker_factory, guideline_search=guideline_search)
            self._EvidencePreparer = EvidencePreparer
            self._progress = lambda *a: None
            self._checkpoint_hook = lambda snapshot: None
            # Build the full selection once so the retriever and its index are ready.
            self.state_message = "Building retriever and loading FAISS index"
            self._preparer(list(AGENTIC_VARIANTS), list(self.available_models))
            self.state, self.state_message = "ready", "Ready"
        except BaseException as exc:  # noqa: BLE001
            traceback.print_exc()
            self._load_error = redact(f"{type(exc).__name__}: {exc}")
            self.state, self.state_message = "error", self._load_error
        finally:
            self._ready.set()

    # ---- per-selection objects -------------------------------------------------
    def _config_path(self, variants, models):
        import yaml
        import hashlib
        key = f"{'-'.join(variants)}__{'-'.join(models)}"
        path = RUNTIME / f"experiment__{hashlib.sha1(key.encode()).hexdigest()[:10]}.yaml"
        data = {**deepcopy(self.base_config), "selected_variants": list(variants),
                "selected_models": list(models)}
        text = "# Generated by webapp/pipeline.py; do not edit.\n" + yaml.safe_dump(data, sort_keys=False)
        if not path.exists() or path.read_text(encoding="utf-8") != text:
            path.write_text(text, encoding="utf-8")
        return path

    def _preparer(self, variants, models):
        # The preparer validates results against its configured variants and models.
        # Construction is cheap: the encoder, retriever and reranker are shared.
        key = (tuple(variants), tuple(models))
        if key not in self._preparers:
            self._preparers[key] = self._EvidencePreparer(
                self._config_path(variants, models), device=self.device,
                checkpoint=lambda snapshot: self._checkpoint_hook(snapshot), **self._factories)
        return self._preparers[key]

    def _assessment_models(self, preparer, models):
        key = tuple(models)
        if key not in self._models:
            from scripts.med_copilot_models import AssessmentPlanModels
            experiment = preparer.experiment
            self._models[key] = AssessmentPlanModels(
                RUNTIME / "condition_plan_models.yaml", list(models),
                temperature=experiment.temperature, max_retries=experiment.max_retries,
                required_shared_keys=experiment.required_credentials)
        return self._models[key]

    def variant_components(self, variants, models):
        return self._preparer(variants, models).experiment.variant_components

    # ---- one patient ---------------------------------------------------------
    def run(self, patient, variants, models, progress):
        from scripts.med_copilot_helpers import new_patient_result
        from scripts.med_copilot_run_file import error_scope

        preparer = self._preparer(variants, models)
        experiment = preparer.experiment
        assessment = self._assessment_models(preparer, models)
        result = new_patient_result(
            patient["id"], model_ids=list(models), variant_ids=list(variants),
            component_plan=experiment.component_plan, variant_components=experiment.variant_components)

        seen = {}

        def on_checkpoint(snapshot):
            for name, component in snapshot["components"].items():
                capture = component.get("capture") or {}
                calls = len((capture.get("model_responses") or {}).get("agent_control", []))
                diags = capture.get("agent_diagnostics") or []
                before_calls, before_diags = seen.get(name, (0, 0))
                if calls > before_calls:
                    progress(f"Agent ({name}): model turn {calls}")
                for diag in diags[before_diags:]:
                    progress(f"Agent ({name}): correction", f"{diag.get('code')}: {diag.get('message')}")
                seen[name] = (calls, len(diags))

        self._checkpoint_hook, self._progress = on_checkpoint, progress
        try:
            progress("Evidence: LangGraph agent selecting evidence")
            preparer.prepare(patient, result)
        finally:
            self._checkpoint_hook = lambda snapshot: None
            self._progress = lambda *a: None

        owner = _MemoryOwner()
        for variant, output in result["variants"].items():
            prompts = output.get("assessment_plan_prompts")
            if prompts is None:
                continue  # Evidence failed; the variant already carries its error.
            messages = [{"role": role, "content": prompts[role]} for role in ("system", "user")]
            for model_id in models:
                progress("Generating ranked conditions and plans", f"{VARIANT_LABELS[variant]} · {model_id}")
                with error_scope(owner, patient_id=patient["id"]):
                    assessment.generate_one(model_id, messages, output["assessment_plans"][model_id])
            output["status"] = ("completed" if all(s["status"] == "completed"
                                                   for s in output["assessment_plans"].values())
                                else "failed_incomplete")
        result["status"] = ("completed" if all(v["status"] == "completed" for v in result["variants"].values())
                            else "failed_incomplete")
        result["errors"] = [{k: e.get(k) for k in ("stage", "exception_type", "message")}
                            for e in (*preparer.errors, *owner.errors)]
        return json.loads(redact(json.dumps(result, ensure_ascii=False, default=str)))


class _MemoryOwner:
    """Error-scope owner that keeps errors in memory instead of a run.json."""

    def __init__(self):
        self.errors, self.metadata = [], {"errors": []}

    def checkpoint(self):
        pass

    def add_error(self, entry):
        self.errors.append(entry)

    @staticmethod
    def redact(text):
        return redact(text)
