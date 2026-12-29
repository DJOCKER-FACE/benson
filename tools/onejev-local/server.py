#!/usr/bin/env python3
"""Local OneJev1.6-0.8B decision server for Benson (CPU, text only).

Serves the same POST /v1/systemone shape as Flide. Benson starts this server itself as a sidecar when
"OneJev (local)" is the helper model: the app spawns it on the first helper request, lets it exit after a
period without requests (--idle-exit, to give the memory back), and stops it when Benson quits. It can also be
started by hand with tools/onejev-local/start.ps1.

It runs the int8 ONNX export of the text decoder of OmniJev/OneJev1.6-0.8B (see NOTICE and LICENSES.md) with
onnxruntime, tokenizers and numpy only.

Supported question types: "noul" (yes/no probability) and "choice" (probability per option, up to 26 options).
Images, video, "box", "score" and other multimodal questions are answered with an empty placeholder, which Benson
treats as "the helper could not decide" and falls back to its own logic. For those, serve the full model with Flide.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import sys
import threading
import time
from collections import OrderedDict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from onejev_onnx import DecisionModel, Unsupported  # noqa: E402

MODEL_NAME = "onejev1.6-0.8b-onnx-int8"
BRIDGE_VERSION = "1.1.0"
MAX_BODY_BYTES = 4 * 1024 * 1024
MAX_CACHE_ENTRIES = 128
CACHE_TTL_SECONDS = 300.0

_model: DecisionModel | None = None
_model_lock = threading.Lock()
_model_dir = ""
_model_threads = 0
_cache_lock = threading.Lock()
_cache: "OrderedDict[str, tuple[float, dict]]" = OrderedDict()
_last_activity = time.monotonic()


def default_model_dir() -> str:
    """%LOCALAPPDATA%\\Benson\\Models\\OneJev on Windows, ~/.local/share/Benson/Models/OneJev elsewhere."""
    if os.name == "nt":
        base = os.environ.get("LOCALAPPDATA") or os.path.join(os.path.expanduser("~"), "AppData", "Local")
        return os.path.join(base, "Benson", "Models", "OneJev")
    return os.path.join(os.path.expanduser("~"), ".local", "share", "Benson", "Models", "OneJev")


def default_threads() -> int:
    """Three quarters of the logical CPUs, capped at 12: fastest on the 8-core/16-thread Ryzen measured."""
    count = os.cpu_count() or 4
    return max(2, min(12, (count * 3) // 4))


def _choice_confidence(probabilities: dict[str, float]) -> float:
    """(p_max - 1/k) / (1 - 1/k): 0 when uniform, 1 when one option holds all mass."""
    k = len(probabilities)
    if k <= 1:
        return 1.0
    top = max(probabilities.values())
    return max(0.0, min(1.0, (top - 1.0 / k) / (1.0 - 1.0 / k)))


def _cache_key(body: dict) -> str:
    material = json.dumps(
        {"state": body.get("state", ""), "questions": body.get("questions"), "media": body.get("media")},
        sort_keys=True, ensure_ascii=False, separators=(",", ":"),
    )
    return hashlib.sha256(material.encode("utf-8")).hexdigest()


def _cache_get(key: str) -> dict | None:
    now = time.monotonic()
    with _cache_lock:
        item = _cache.get(key)
        if item is None:
            return None
        expires, result = item
        if expires < now:
            _cache.pop(key, None)
            return None
        _cache.move_to_end(key)
        return result


def _cache_put(key: str, result: dict) -> None:
    with _cache_lock:
        _cache[key] = (time.monotonic() + CACHE_TTL_SECONDS, result)
        _cache.move_to_end(key)
        while len(_cache) > MAX_CACHE_ENTRIES:
            _cache.popitem(last=False)


def answer_request(body: dict) -> dict:
    """Turns one System One request body into an answers object."""
    state = body.get("state", "")
    questions = body.get("questions")
    if not isinstance(questions, dict) or not questions:
        raise ValueError("questions must be a non-empty object")

    key = _cache_key(body)
    cached = _cache_get(key)
    if cached is not None:
        return {"model": cached["model"], "answers": cached["answers"], "usage": cached["usage"], "cached": True}

    supported: dict[str, dict] = {}
    for qkey, q in questions.items():
        if not isinstance(q, dict):
            continue
        qtype = q.get("type")
        if qtype == "noul":
            supported[qkey] = {"type": "noul", "instructions": q.get("instructions")}
        elif qtype == "choice":
            criteria = q.get("criteria")
            if isinstance(criteria, dict) and 2 <= len(criteria) <= 26:
                supported[qkey] = {"type": "choice", "instructions": q.get("instructions"), "criteria": criteria}

    answers: dict[str, dict] = {}
    input_tokens = 0
    if supported:
        global _model
        with _model_lock:
            if _model is None:
                # The idle watcher unloaded the model to give its RAM back; reload it (about a second).
                _model = DecisionModel(_model_dir, threads=_model_threads)
            raw = _model.decide(state, supported)
        input_tokens = int(raw.get("usage", {}).get("input_tokens", 0))
        for qkey, ans in raw["answers"].items():
            if ans.get("type") == "choice" and isinstance(ans.get("probabilities"), dict):
                ans["confidence"] = _choice_confidence(ans["probabilities"])
            answers[qkey] = ans

    # Question types this CPU bridge cannot answer (box, score, text, span, ...): tell Benson plainly that no
    # answer is available instead of failing the whole request, so it can fall back for that one check.
    for qkey, q in questions.items():
        if qkey not in answers:
            qtype = q.get("type") if isinstance(q, dict) else None
            placeholder: dict = {"type": qtype or "unknown", "found": False}
            if qtype == "box":
                placeholder.update({"box": None, "confidence": 0.0})
            answers[qkey] = placeholder

    result = {
        "model": MODEL_NAME,
        "answers": answers,
        "usage": {"input_tokens": input_tokens, "output_tokens": len(answers)},
    }
    # Cache only real answers (a missing model or an error never reaches here).
    _cache_put(key, result)
    return result


class Handler(BaseHTTPRequestHandler):
    server_version = "OneJevLocal/" + BRIDGE_VERSION
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt: str, *args) -> None:
        if os.environ.get("ONEJEV_VERBOSE"):
            sys.stderr.write("%s - %s\n" % (self.address_string(), fmt % args))

    def _touch(self) -> None:
        global _last_activity
        _last_activity = time.monotonic()

    def _send_json(self, status: int, payload: dict) -> None:
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self) -> None:  # noqa: N802
        self._touch()
        path = self.path.split("?", 1)[0]
        if path in ("/health", "/healthz"):
            self._send_json(200, {"status": "ok", "model": MODEL_NAME, "family": "onejev", "version": BRIDGE_VERSION})
        elif path == "/v1/models":
            self._send_json(200, {"object": "list", "data": [{"id": MODEL_NAME, "object": "model", "owned_by": "local"}]})
        else:
            self._send_json(404, {"error": "not found"})

    def do_POST(self) -> None:  # noqa: N802
        self._touch()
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
            started = time.perf_counter()
            result = answer_request(body)
            cached = result.pop("cached", False)
            result["meta"] = {
                "latency_ms": round((time.perf_counter() - started) * 1000.0, 1),
                "engine": "onejev-onnx-local",
                "cached": bool(cached),
            }
            self._send_json(200, result)
        except (ValueError, json.JSONDecodeError) as ex:
            self._send_json(422, {"detail": str(ex)})
        except Unsupported as ex:
            self._send_json(422, {"detail": str(ex)})
        except Exception as ex:  # pragma: no cover - last-resort server error
            self._send_json(500, {"detail": f"{type(ex).__name__}: {ex}"})


class Server(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def handle_error(self, request, client_address) -> None:  # a client that hung up is not an error worth a traceback
        exc = sys.exc_info()[1]
        if isinstance(exc, (ConnectionResetError, ConnectionAbortedError, BrokenPipeError)):
            return
        super().handle_error(request, client_address)


def _idle_watch(server: ThreadingHTTPServer, idle_unload: float, idle_exit: float) -> None:
    global _model
    while True:
        time.sleep(1.0)
        idle = time.monotonic() - _last_activity
        if idle_unload > 0 and idle >= idle_unload and _model is not None:
            with _model_lock:
                if _model is not None and time.monotonic() - _last_activity >= idle_unload:
                    _model = None
                    gc.collect()
        if idle_exit > 0 and idle >= idle_exit:
            try:
                server.shutdown()
            except Exception:
                pass
            return


def main() -> int:
    global _model, _last_activity, _model_dir, _model_threads
    parser = argparse.ArgumentParser(description="Local OneJev1.6-0.8B System One server for Benson (CPU, text only)")
    parser.add_argument("--host", default="127.0.0.1", help="bind address (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8000, help="port (default: 8000)")
    parser.add_argument("--model-dir", default=default_model_dir(), help="folder with model.onnx and tokenizer.json")
    parser.add_argument("--threads", type=int, default=default_threads(), help="CPU threads (default: 3/4 of logical CPUs, max 12)")
    parser.add_argument("--idle-unload", type=float, default=0.0, help="unload the model (free its RAM) after this many idle seconds; reloaded on the next request (0: never)")
    parser.add_argument("--idle-exit", type=float, default=0.0, help="exit after this many seconds without a request (0: never)")
    args = parser.parse_args()

    model_onnx = os.path.join(args.model_dir, "model.onnx")
    tokenizer = os.path.join(args.model_dir, "tokenizer.json")
    if not os.path.isfile(model_onnx) or not os.path.isfile(tokenizer):
        sys.stderr.write(
            f"OneJev ONNX model not found in {args.model_dir}.\n"
            "Run start.ps1 (Windows) or download_model.py once, or pass --model-dir.\n")
        return 2

    _model_dir = args.model_dir
    _model_threads = args.threads
    sys.stderr.write(f"Loading OneJev ONNX model from {args.model_dir} ({args.threads} threads)...\n")
    sys.stderr.flush()
    _model = DecisionModel(args.model_dir, threads=args.threads)
    _last_activity = time.monotonic()
    server = Server((args.host, args.port), Handler)
    sys.stderr.write(f"OneJev local server listening on http://{args.host}:{args.port}/v1/systemone\n")
    sys.stderr.flush()
    if args.idle_unload > 0 or args.idle_exit > 0:
        threading.Thread(target=_idle_watch, args=(server, args.idle_unload, args.idle_exit), daemon=True).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
