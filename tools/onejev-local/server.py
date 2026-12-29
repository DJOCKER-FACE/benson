#!/usr/bin/env python3
"""Local OneJev1.6-0.8B decision server for Benson (official OmniJev/OneJev1.6-0.8B model, CPU via Transformers).

Serves the same POST /v1/systemone shape as Flide. Benson starts this server itself as a sidecar when
"OneJev (local)" is the helper model: the app spawns it when a session wakes or on the first helper request,
unloads the model after a period without requests (--idle-unload, to give the memory back), and stops it when
Benson quits or the session sleeps. It can also be started by hand with tools/onejev-local/start.ps1.

This runs the *official* checkpoint from https://huggingface.co/OmniJev/OneJev1.6-0.8B (the full multimodal
model, ~1.7 GB) with PyTorch on the CPU. Prompts, answer-slot letters and readout follow the OneJev format
in Flide (Apache-2.0): a single forward pass per question; the probabilities are the softmax over the output
head's logits for that question's answer letters (A, B, ...) at the prompt's last token.

Supported question types: "noul" (yes/no probability), "choice" (probability per option, up to 256 options) and
"score". Images can be sent in "media" (data URLs) and referenced as <image:N> in the state; video frames are
not handled here. "box" questions are not answered by this model family (they get a found=false placeholder).
"""
from __future__ import annotations

import argparse
import base64
import gc
import hashlib
import io
import json
import os
import sys
import threading
import time
from collections import OrderedDict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import onejev_prompt as op  # noqa: E402

MODEL_NAME = "OneJev1.6-0.8B"
BRIDGE_VERSION = "2.0.0"
HF_REPO = "OmniJev/OneJev1.6-0.8B"
MAX_BODY_BYTES = 8 * 1024 * 1024
MAX_CACHE_ENTRIES = 128
CACHE_TTL_SECONDS = 300.0

_model = None
_processor = None
_tokenizer = None
_slot_labels: list[str] = []
_slot_ids: list[int] = []
_calibration: dict[str, float] = {}
_model_dir = ""
_threads = 12
_model_lock = threading.Lock()
_cache_lock = threading.Lock()
_cache: "OrderedDict[str, tuple[float, dict]]" = OrderedDict()
_last_activity = time.monotonic()


def default_model_dir() -> str:
    """%LOCALAPPDATA%\\Benson\\Models\\OneJev\\OneJev1.6-0.8B on Windows."""
    if os.name == "nt":
        base = os.environ.get("LOCALAPPDATA") or os.path.join(os.path.expanduser("~"), "AppData", "Local")
        return os.path.join(base, "Benson", "Models", "OneJev", "OneJev1.6-0.8B")
    return os.path.join(os.path.expanduser("~"), ".local", "share", "Benson", "Models", "OneJev", "OneJev1.6-0.8B")


def default_threads() -> int:
    count = os.cpu_count() or 4
    return max(2, min(12, (count * 3) // 4))


def _choice_confidence(probabilities: dict[str, float]) -> float:
    k = len(probabilities)
    if k <= 1:
        return 1.0
    top = max(probabilities.values())
    return max(0.0, min(1.0, (top - 1.0 / k) / (1.0 - 1.0 / k)))


def _log(message: str) -> None:
    """Writes a line to stderr; never fails when the parent closed our pipe (e.g. Benson was killed)."""
    try:
        sys.stderr.write(message if message.endswith("\n") else message + "\n")
        sys.stderr.flush()
    except Exception:
        pass


def _load_calibration(model_dir: str) -> dict[str, float]:
    path = os.path.join(model_dir, "calibration.json")
    if os.path.isfile(path):
        try:
            with open(path, "r", encoding="utf-8") as f:
                return {str(k): float(v) for k, v in (json.load(f).get("temperatures") or {}).items()}
        except Exception:
            pass
    return {}


def _temperature(kind: str, k: int) -> float:
    return _calibration.get(f"{kind}:{k}", _calibration.get(kind, 1.0))


def _ensure_loaded() -> None:
    """Loads the official checkpoint if it is not in memory (after an idle unload)."""
    global _model, _processor, _tokenizer, _slot_labels, _slot_ids
    if _model is not None:
        return
    import torch
    from transformers import AutoProcessor, AutoModelForMultimodalLM

    t0 = time.time()
    if _processor is None:
        _processor = AutoProcessor.from_pretrained(_model_dir)
        _tokenizer = _processor.tokenizer
        _tokenizer.padding_side = "right"
        _slot_labels, _slot_ids = op.build_slots(_tokenizer)
    _model = AutoModelForMultimodalLM.from_pretrained(
        _model_dir, dtype=torch.bfloat16, low_cpu_mem_usage=True)
    _model.eval()
    _log(f"Loaded {HF_REPO} on CPU ({_threads} threads) in {time.time() - t0:.1f}s")


def _unload_model() -> None:
    global _model
    if _model is None:
        return
    _model = None
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass
    _log("OneJev model unloaded after idle time")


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


def _decode_media(media: list) -> list[dict]:
    """Images as PIL RGB from data URLs / base64 strings. Local paths and URLs are refused."""
    from PIL import Image

    images = []
    for i, item in enumerate(media or []):
        if not isinstance(item, dict) or item.get("type") != "image":
            raise ValueError(f"media[{i}]: only type='image' is supported by this local server")
        raw = item.get("data")
        if not isinstance(raw, str) or not raw:
            raise ValueError(f"media[{i}]: image needs data (a data URL or base64 string)")
        payload = raw.split(",", 1)[1] if raw.startswith("data:") else raw
        try:
            blob = base64.b64decode(payload, validate=False)
            images.append(Image.open(io.BytesIO(blob)).convert("RGB"))
        except Exception as ex:
            raise ValueError(f"media[{i}]: cannot read image ({ex})") from None
    return images


def _media_parts(text: str, media: list) -> list[dict]:
    """Splits a user turn into text and image parts at <image:N> placeholders (1-based, once each, in order)."""
    import re

    parts: list[dict] = []
    pos = 0
    seen: list[int] = []
    for m in re.finditer(r"<(image):(\d+)>", text):
        if m.start() > pos:
            parts.append({"type": "text", "text": text[pos:m.start()]})
        n = int(m.group(2))
        if n < 1 or n > len(media):
            raise ValueError(f"placeholder {m.group(0)} does not match media {n} of {len(media)}")
        parts.append({"type": "image"})
        seen.append(n)
        pos = m.end()
    if pos < len(text):
        parts.append({"type": "text", "text": text[pos:]})
    if seen != list(range(1, len(media) + 1)):
        raise ValueError("images must be referenced once each, in order, by <image:1> ...")
    return parts


def _chat_prompt(messages: list[dict]) -> str:
    return _processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)


def _slot_probs(logits_row, n_slots: int, kind: str):
    import torch

    z = logits_row[_slot_ids[:n_slots]].float()
    temp = _temperature(kind, n_slots)
    if temp and temp != 1.0:
        z = z / temp
    return torch.softmax(z, dim=-1).tolist()


def _infer(rendered: list[op.RenderedQuestion], state, media: list[dict]) -> tuple[dict[str, dict], int]:
    """Runs the official model and returns (answers by question key, input token count)."""
    import torch

    answers: dict[str, dict] = {}
    images = _decode_media(media) if media else []
    total_tokens = 0
    with torch.inference_mode():
        if images:
            from PIL import Image  # noqa: F401
            for r in rendered:
                messages = op.build_messages(state, r.suffix)
                user_text = messages[-1]["content"]
                messages = messages[:-1] + [{"role": "user", "content": _media_parts(user_text, media)}]
                prompt = _chat_prompt(messages)
                enc = _processor(text=[prompt], images=images, return_tensors="pt")
                out = _model(**enc, use_cache=False)
                mask = enc["attention_mask"][0]
                last = int(mask.sum().item()) - 1
                probs = _slot_probs(out.logits[0, last], r.n_slots, r.kind)
                total_tokens += int(mask.sum().item())
                answers[r.qid] = _format_answer(r, probs)
        else:
            prompts = [_chat_prompt(op.build_messages(state, r.suffix)) for r in rendered]
            enc = _tokenizer(prompts, return_tensors="pt", padding=True, add_special_tokens=False)
            out = _model(**enc, use_cache=False)
            mask = enc["attention_mask"]
            total_tokens = int(mask.sum().item())
            for i, r in enumerate(rendered):
                last = int(mask[i].sum().item()) - 1
                probs = _slot_probs(out.logits[i, last], r.n_slots, r.kind)
                answers[r.qid] = _format_answer(r, probs)
    return answers, total_tokens


def _format_answer(r: op.RenderedQuestion, probs: list[float]) -> dict:
    if r.kind == "noul":
        return {"type": "noul", "noul": float(probs[0])}
    if r.kind == "choice":
        dist = {label: float(p) for label, p in zip(r.labels, probs)}
        total = sum(dist.values()) or 1.0
        dist = {k: v / total for k, v in dist.items()}
        return {
            "type": "choice",
            "choice": max(dist, key=dist.get),
            "probabilities": dist,
            "confidence": _choice_confidence(dist),
        }
    # score: expected level, from 0 to n-1
    total = sum(probs) or 1.0
    expected = sum(i * p for i, p in enumerate(probs)) / total
    return {
        "type": "score",
        "score": float(expected),
        "probabilities": {label: float(p) / total for label, p in zip(r.labels, probs)},
    }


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

    rendered: list[op.RenderedQuestion] = []
    unsupported: list[tuple[str, dict | None]] = []
    for qid, q in questions.items():
        if isinstance(q, dict) and q.get("type") in ("noul", "choice", "score"):
            try:
                rendered.append(op.render_question(qid, q))
            except ValueError:
                unsupported.append((qid, q))
        else:
            unsupported.append((qid, q if isinstance(q, dict) else None))

    media = body.get("media") or []
    if not isinstance(media, list):
        raise ValueError("media must be a list")
    if rendered:
        with _model_lock:
            _ensure_loaded()
            answers, input_tokens = _infer(rendered, state, media)
    else:
        answers, input_tokens = {}, 0

    for qid, q in unsupported:
        qtype = q.get("type") if isinstance(q, dict) else None
        placeholder: dict = {"type": qtype or "unknown", "found": False}
        if qtype == "box":
            placeholder.update({"box": None, "confidence": 0.0})
        answers[qid] = placeholder

    result = {
        "model": MODEL_NAME,
        "answers": answers,
        "usage": {"input_tokens": input_tokens, "output_tokens": len(rendered)},
    }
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
        elif path in ("/warmup", "/warm"):
            # Called when a Benson session wakes: reloads the model if it was unloaded after idle time.
            try:
                with _model_lock:
                    _ensure_loaded()
                self._send_json(200, {"status": "ok", "loaded": True})
            except Exception as ex:
                self._send_json(500, {"status": "error", "detail": f"{type(ex).__name__}: {ex}"})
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
            self._send_json(422, {"detail": f"request body must be 1 byte to {MAX_BODY_BYTES // (1024 * 1024)} MB of JSON"})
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
                "engine": "onejev-omni-cpu",
                "cached": bool(cached),
            }
            self._send_json(200, result)
        except (ValueError, json.JSONDecodeError) as ex:
            self._send_json(422, {"detail": str(ex)})
        except Exception as ex:  # pragma: no cover - last-resort server error
            self._send_json(500, {"detail": f"{type(ex).__name__}: {ex}"})


class Server(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def handle_error(self, request, client_address) -> None:
        exc = sys.exc_info()[1]
        if isinstance(exc, (ConnectionResetError, ConnectionAbortedError, BrokenPipeError)):
            return
        super().handle_error(request, client_address)


def _idle_watch(server: ThreadingHTTPServer, idle_unload: float, idle_exit: float) -> None:
    while True:
        time.sleep(1.0)
        idle = time.monotonic() - _last_activity
        if idle_unload > 0 and idle >= idle_unload and _model is not None:
            with _model_lock:
                if _model is not None and time.monotonic() - _last_activity >= idle_unload:
                    _unload_model()
        if idle_exit > 0 and idle >= idle_exit:
            try:
                server.shutdown()
            except Exception:
                pass
            return


def main() -> int:
    global _model, _last_activity, _model_dir, _threads, _calibration
    parser = argparse.ArgumentParser(description="Local OneJev1.6-0.8B System One server for Benson (official model, CPU)")
    parser.add_argument("--host", default="127.0.0.1", help="bind address (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8000, help="port (default: 8000)")
    parser.add_argument("--model-dir", default=default_model_dir(), help="folder holding the OmniJev/OneJev1.6-0.8B files")
    parser.add_argument("--threads", type=int, default=default_threads(), help="CPU threads (default: 3/4 of logical CPUs, max 12)")
    parser.add_argument("--idle-unload", type=float, default=0.0, help="unload the model after this many idle seconds (reloaded on the next request; 0: never)")
    parser.add_argument("--idle-exit", type=float, default=0.0, help="exit after this many seconds without a request (0: never)")
    args = parser.parse_args()

    if not os.path.isfile(os.path.join(args.model_dir, "model.safetensors")) or not os.path.isfile(os.path.join(args.model_dir, "config.json")):
        _log(f"Official OneJev1.6-0.8B model not found in {args.model_dir}.\n"
             "Run download_model.py once (or start.ps1), or pass --model-dir.")
        return 2

    _model_dir = args.model_dir
    _threads = max(1, int(args.threads))
    _calibration = _load_calibration(args.model_dir)
    import torch
    torch.set_num_threads(_threads)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass

    # Load once at start so /health turning ok means requests are fast; also keeps startup lazy model loading out of
    # the first user request after an idle exit.
    _ensure_loaded()
    _last_activity = time.monotonic()
    server = Server((args.host, args.port), Handler)
    _log(f"OneJev local server listening on http://{args.host}:{args.port}/v1/systemone")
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
