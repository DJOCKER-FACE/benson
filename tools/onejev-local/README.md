# Local OneJev helper for Benson

Runs the text part of [OneJev1.6-0.8B](https://huggingface.co/OmniJev/OneJev1.6-0.8B) on this computer and serves
the System One API that Benson's helper model uses (`POST /v1/systemone`).

Benson uses the helper model for:

- deciding whether speech is addressed to Benson (open-mic side talk and "go to sleep"),
- judging whether a sentence with the wake word was said *to* Benson or *about* it,
- screening web page text for prompt injection,
- picking the right accessibility element or button.

## Benson runs it for you

Choose **Settings → Helper model → OneJev (local)**. Nothing needs to be running beforehand:

- **Started with your session:** when a session wakes (you say Benson's name or press the talk key) and the OneJev
  helper is selected, Benson launches this server as its own hidden child process in the background, so the first
  check is already fast. It can also start on the first helper request if the session was already awake. It is never
  a separate service you have to keep open.
- **Idle = no model in RAM:** after 60 seconds without a helper request the server unloads the ONNX model and gives
  back its ~1.2 GB (the next request reloads it in about a second). When the session ends ("sleep" or the open-mic
  window runs out) or Benson quits, Benson stops the server process completely; a 10-minute idle exit is the safety
  net if Benson is ever killed without cleaning up.
- **One copy of everything:** the model lives in `%LOCALAPPDATA%\Benson\Models\OneJev` and the Python environment
  in `%LOCALAPPDATA%\Benson\Runtime\onejev\venv`. The scripts are bundled with the app under `Resources\OneJev`.
  If the environment or model is missing (first run on a new PC), Benson creates/downloads it once.

## Speed and memory

- The ONNX session uses all available fusions, no memory pattern buffer, one inter-op thread and three quarters of
  the logical CPUs (12 threads on an 8-core/16-thread Ryzen), which measured about 15% faster than defaults.
- Request answers are cached for 5 minutes (up to 128 entries, keyed by a SHA-256 of the request), so repeated page
  text, the same UI element list or the same transcript returns instantly.
- Name checks ask only the one question they need (yes/no "addressed to Benson" instead of both), halving their
  tokens and latency.
- Open-mic triage asks the second ("wants to sleep") question only when the words sound like a stop/sleep request,
  or when the first answer says the speech probably is not addressed to Benson. Ordinary commands run one question
  instead of two, roughly halving latency; side chatter is still checked with both before it is ignored.

On the reference 8-core Ryzen 9 8945HS this gives about 0.22 s for a name check and 0.23–0.48 s for triage, instead
of 0.5–0.85 s before.

## Manual start (optional)

```powershell
cd tools\onejev-local
.\start.ps1
```

Uses the same shared runtime folder and model as the app. The first run on a machine without them creates the venv,
installs `onnxruntime`, `tokenizers` and `numpy`, and downloads the
[int8 ONNX text-decoder export](https://huggingface.co/altertable-ai/onejev1.6-0.8b-onnx-int8) (~1 GB).

This bridge runs on the CPU and answers `noul` (yes/no) and `choice` questions. It does **not** read images, so
button grounding by a picture is skipped and Benson falls back to its normal accessibility / OCR lookup. On a
machine with a supported GPU, you can instead serve the full multimodal model with
[Flide](https://github.com/OmniJev/Flide):

```bash
uv venv -p 3.12 && source .venv/bin/activate
uv pip install flide torchvision
flide serve --model OmniJev/OneJev1.6-0.8B --host 127.0.0.1 --port 8000
```

Point Benson's helper Server URL at that `/v1/systemone` address. Flide adds `box` (visual grounding) and
image/video questions. Benson only auto-starts its own bridge for a `127.0.0.1` / `localhost` URL; an external
server is never stopped by Benson.

## Files

| file | what it is |
| --- | --- |
| `server.py` | the small `/v1/systemone` HTTP bridge with answer cache and idle exit |
| `onejev_onnx.py` | OneJev's prompt and readout, from the ONNX export package (Apache-2.0), with tuned ONNX Runtime options |
| `download_model.py` | downloads `model.onnx` and `tokenizer.json` from Hugging Face into `%LOCALAPPDATA%\Benson\Models\OneJev` |
| `start.ps1` | manual Windows launcher: creates the runtime venv, installs, downloads, serves |
| `NOTICE`, `LICENSES.md`, `LICENSE` | attribution and licences of the model and export |

## API

```bash
curl http://127.0.0.1:8000/v1/systemone -H "Content-Type: application/json" -d '{
  "state": {"assistant_name": "benson", "active_app": "Notepad", "heard_speech": "Benson, close the window"},
  "questions": {
    "addressed_to_assistant": {"type": "noul", "instructions": "Is the speaker talking to the assistant?"},
    "wants_sleep": {"type": "noul", "instructions": "Is the speaker telling the assistant to stop listening?"}
  }
}'
```

`GET /health` and `GET /v1/models` are there too. `--idle-unload SECONDS` unloads the model after that long without
a request (reloaded on the next one); `--idle-exit SECONDS` makes the server exit; `--threads N` overrides the CPU
thread count.
