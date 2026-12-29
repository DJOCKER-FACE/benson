#!/usr/bin/env python3
"""Local OneJev1.6-0.8B decision server for Benson (CPU, text only).

Serves the same POST /v1/systemone shape as Flide, so Benson's "OneJev (local)" helper model can point at
http://127.0.0.1:8000/v1/systemone without any cloud key. It runs the int8 ONNX export of the text decoder of
OmniJev/OneJev1.6-0.8B (see NOTICE and LICENSES.md) with onnxruntime, tokenizers and numpy only.

Supported question types: "noul" (yes/no probability) and "choice" (probability per option, up to 26 options).
Images, video, "box", "score" and other multimodal questions are answered with an empty placeholder, which Benson
treats as "the helper could not decide" and falls back to its own logic. For those, serve the full model with Flide.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from onejev_onnx import DecisionModel, Unsupported  # noqa: E402

MODEL_NAME = "onejev1.6-0.8b-onnx-int8"
BRIDGE_VERSION = "1.0.0"
MAX_BODY_BYTES = 4 * 1024 * 1024

_model: DecisionModel | None = None
_model_lock = threading.Lock()


def _choice_confidence(probabilities: dict[str, float]) -> float:
    """(p_max - 1/k) / (1 - 1/k): 0 when uniform, 1 when one option holds all mass."""
    k = len(probabilities)
    if k <= 1:
        return 1.0
    top = max(probabilities.values())
    return max(0.0, min(1.0, (top - 1.0 / k) / (1.0 - 1.0 / k)))


def answer_request(body: dict) -> dict:
    """Turns one System One request body into an answers object."""
    state = body.get("state", "")
    questions = body.get("questions")
    if not isinstance(questions, dict) or not questions:
        raise ValueError("questions must be a non-empty object")

    supported: dict[str, dict] = {}
    for key, q in questions.items():
        if not isinstance(q, dict):
            continue
        qtype = q.get("type")
        if qtype == "noul":
            supported[key] = {"type": "noul", "instructions": q.get("instructions")}
        elif qtype == "choice":
            criteria = q.get("criteria")
            if isinstance(criteria, dict) and 2 <= len(criteria) <= 26:
                supported[key] = {"type": "choice", "instructions": q.get("instructions"), "criteria": criteria}

    answers: dict[str, dict] = {}
    input_tokens = 0
    if supported:
        assert _model is not None
        with _model_lock:
            raw = _model.decide(state, supported)
        input_tokens = int(raw.get("usage", {}).get("input_tokens", 0))
        for key, ans in raw["answers"].items():
            if ans.get("type") == "choice" and isinstance(ans.get("probabilities"), dict):
                ans["confidence"] = _choice_confidence(ans["probabilities"])
            answers[key] = ans

    # Question types this CPU bridge cannot answer (box, score, text, span, ...): tell Benson plainly that no
    # answer is available instead of failing the whole request, so it can fall back for that one check.
    for key, q in questions.items():
        if key not in answers:
            qtype = q.get("type") if isinstance(q, dict) else None
            placeholder: dict = {"type": qtype or "unknown", "found": False}
            if qtype == "box":
                placeholder.update({"box": None, "confidence": 0.0})
            answers[key] = placeholder

    return {
        "model": MODEL_NAME,
        "answers": answers,
        "usage": {"input_tokens": input_tokens, "output_tokens": len(answers)},
    }


class Handler(BaseHTTPRequestHandler):
    server_version = "OneJevLocal/" + BRIDGE_VERSION
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt: str, *args) -> None:  # quiet, one line per request is enough
        if os.environ.get("ONEJEV_VERBOSE"):
            sys.stderr.write("%s - %s\n" % (self.address_string(), fmt % args))

    def _send_json(self, status: int, payload: dict) -> None:
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self) -> None:  # noqa: N802
        path = self.path.split("?", 1)[0]
        if path in ("/health", "/healthz"):
            self._send_json(200, {"status": "ok", "model": MODEL_NAME, "family": "onejev", "version": BRIDGE_VERSION})
        elif path == "/v1/models":
            self._send_json(200, {"object": "list", "data": [{"id": MODEL_NAME, "object": "model", "owned_by": "local"}]})
        else:
            self._send_json(404, {"error": "not found"})

    def do_POST(self) -> None:  # noqa: N802
        path = self.path.split("?", 1)[0]
        if path != "/v1/systemone":
            self._send_json(404, {"error": "not found"})
            return
        try:
            length = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            length = 0
        if length <= 0 or length > MAX_BODY_BYTES:
            self._send_json(422, {"detail": "request body must be 1 byte to 4 MB of JSON"})
            return
        try:
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            if not isinstance(body, dict):
                raise ValueError("body must be a JSON object")
            started = time.time()
            result = answer_request(body)
            result["meta"] = {"latency_ms": round((time.time() - started) * 1000.0, 1), "engine": "onejev-onnx-local"}
            self._send_json(200, result)
        except (ValueError, json.JSONDecodeError) as ex:
            self._send_json(422, {"detail": str(ex)})
        except Unsupported as ex:
            self._send_json(422, {"detail": str(ex)})
        except Exception as ex:  # pragma: no cover - last-resort server error
            self._send_json(500, {"detail": f"{type(ex).__name__}: {ex}"})


def main() -> int:
    global _model
    parser = argparse.ArgumentParser(description="Local OneJev1.6-0.8B System One server for Benson (CPU, text only)")
    parser.add_argument("--host", default="127.0.0.1", help="bind address (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8000, help="port (default: 8000)")
    parser.add_argument("--model-dir", default=os.path.join(HERE, "model"), help="folder with model.onnx and tokenizer.json")
    parser.add_argument("--threads", type=int, default=max(1, min(8, (os.cpu_count() or 4))), help="CPU threads")
    args = parser.parse_args()

    model_onnx = os.path.join(args.model_dir, "model.onnx")
    tokenizer = os.path.join(args.model_dir, "tokenizer.json")
    if not os.path.isfile(model_onnx) or not os.path.isfile(tokenizer):
        sys.stderr.write(
            f"OneJev ONNX model not found in {args.model_dir}.\n"
            "Run start.ps1 (Windows) or scripts/download_model.py once, or pass --model-dir.\n")
        return 2

    sys.stderr.write(f"Loading OneJev ONNX model from {args.model_dir} ({args.threads} threads)...\n")
    _model = DecisionModel(args.model_dir, threads=args.threads)
    server = ThreadingHTTPServer((args.host, args.port), Handler)
    sys.stderr.write(f"OneJev local server listening on http://{args.host}:{args.port}/v1/systemone\n")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
