"""Local web UI for the LangGraph agentic MED-COPILOT pipeline.

    agentic-ai/bin/python webapp/server.py            # http://127.0.0.1:8765
    agentic-ai/bin/python webapp/server.py --port 9000 --ollama-base http://127.0.0.1:11434/v1

Standard library only (no new dependencies). Binds to 127.0.0.1 by default.
"""

from __future__ import annotations

import argparse
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import sys
from urllib.parse import urlsplit

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from webapp.pipeline import (  # noqa: E402
    AGENTIC_VARIANTS, VARIANT_LABELS, JobQueue, PipelineService, validate_patient, validate_selection,
)

STATIC = Path(__file__).resolve().parent / "static"
MAX_BODY = 5 * 1024 * 1024
MAX_PATIENTS = 20


def load_samples(limit=8):
    """A few prepared synthetic test patients (subjective/objective only)."""
    path = Path(__file__).resolve().parents[1] / "experiments/input/test_so.jsonl"
    samples = []
    try:
        with path.open(encoding="utf-8") as source:
            for line in source:
                if line.strip():
                    record = json.loads(line)
                    samples.append({k: record.get(k) for k in ("id", "subjective", "objective")})
                if len(samples) >= limit:
                    break
    except (OSError, json.JSONDecodeError):
        pass
    return samples


def make_handler(service, jobs):
    class Handler(BaseHTTPRequestHandler):
        server_version = "MedCopilotWeb/1.0"

        def log_message(self, fmt, *args):  # quieter console: polling GETs are not logged
            if getattr(self, "command", None) != "GET":
                super().log_message(fmt, *args)

        # ---- helpers ------------------------------------------------------
        def _send(self, status, body, content_type="application/json; charset=utf-8", headers=None):
            data = body if isinstance(body, bytes) else json.dumps(body, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            for key, value in (headers or {}).items():
                self.send_header(key, value)
            self.end_headers()
            self.wfile.write(data)

        def _error(self, status, message):
            self._send(status, {"error": message})

        def _json_body(self):
            length = int(self.headers.get("Content-Length") or 0)
            if length <= 0:
                raise ValueError("Request body is empty")
            if length > MAX_BODY:
                raise ValueError(f"Request body is larger than {MAX_BODY // (1024 * 1024)} MB")
            try:
                return json.loads(self.rfile.read(length).decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                raise ValueError(f"Invalid JSON: {exc}") from None

        def _same_origin(self):
            # Block cross-site form posts from other pages open in the browser.
            origin = self.headers.get("Origin")
            return origin is None or urlsplit(origin).netloc == self.headers.get("Host")

        # ---- routes ---------------------------------------------------------
        def do_GET(self):
            path = urlsplit(self.path).path
            if path in ("/", "/index.html"):
                return self._send(HTTPStatus.OK, (STATIC / "index.html").read_bytes(), "text/html; charset=utf-8")
            if path == "/api/status":
                return self._send(HTTPStatus.OK, {
                    "state": service.state, "message": service.state_message,
                    "variants": [{"id": v, "label": VARIANT_LABELS[v]} for v in AGENTIC_VARIANTS],
                    "models": service.model_info(),
                })
            if path == "/api/sample":
                return self._send(HTTPStatus.OK, {"patients": load_samples()})
            if path == "/api/jobs":
                return self._send(HTTPStatus.OK, {"jobs": [
                    {**job.public(include_result=False), "position": jobs.position(job)} for job in jobs.list()]})
            if path.startswith("/api/jobs/"):
                parts = path.split("/")[3:]
                job = jobs.get(parts[0]) if parts else None
                if job is None:
                    return self._error(HTTPStatus.NOT_FOUND, "Job not found")
                if len(parts) == 2 and parts[1] == "raw":
                    if job.raw is None:
                        return self._error(HTTPStatus.NOT_FOUND, "Result not available yet")
                    return self._send(HTTPStatus.OK, json.dumps(job.raw, ensure_ascii=False, indent=1).encode(),
                                      headers={"Content-Disposition": f'attachment; filename="{job.id}.json"'})
                return self._send(HTTPStatus.OK, {**job.public(), "position": jobs.position(job)})
            return self._error(HTTPStatus.NOT_FOUND, "Not found")

        def do_POST(self):
            if urlsplit(self.path).path != "/api/jobs":
                return self._error(HTTPStatus.NOT_FOUND, "Not found")
            if not self._same_origin():
                return self._error(HTTPStatus.FORBIDDEN, "Cross-origin request refused")
            try:
                body = self._json_body()
                if not isinstance(body, dict):
                    raise ValueError("Body must be a JSON object")
                records = body.get("patients")
                if not isinstance(records, list) or not records:
                    raise ValueError("'patients' must be a non-empty list")
                if len(records) > MAX_PATIENTS:
                    raise ValueError(f"At most {MAX_PATIENTS} patients per submission")
                patients = [validate_patient(r, i + 1 if len(records) > 1 else None) for i, r in enumerate(records)]
                variants, models = validate_selection(body.get("variants"), body.get("models"),
                                                      service.available_models)
                created = jobs.submit(patients, variants, models)
            except ValueError as exc:
                return self._error(HTTPStatus.BAD_REQUEST, str(exc))
            return self._send(HTTPStatus.ACCEPTED, {"jobs": [job.id for job in created]})

    return Handler


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--config", type=Path,
                        default=Path(__file__).resolve().parents[1] / "experiments/configs/experiment.yaml",
                        help="Experiment config to read (never modified)")
    parser.add_argument("--ollama-base", default=None,
                        help="Override the Ollama endpoint for local models, e.g. http://127.0.0.1:11434/v1")
    parser.add_argument("--threads", type=int, default=2, help="CPU threads for the encoder/reranker")
    args = parser.parse_args(argv)

    if args.host not in ("127.0.0.1", "localhost", "::1"):
        print("Warning: serving beyond localhost exposes your API keys' spending to anyone who can reach it.",
              file=sys.stderr)
    service = PipelineService(args.config, ollama_base=args.ollama_base, threads=args.threads)
    jobs = JobQueue(service)
    service.start_loading()
    server = ThreadingHTTPServer((args.host, args.port), make_handler(service, jobs))
    print(f"MED-COPILOT web UI: http://{args.host}:{args.port}  (models load in the background)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        jobs.stop()
        server.server_close()


if __name__ == "__main__":
    main()
