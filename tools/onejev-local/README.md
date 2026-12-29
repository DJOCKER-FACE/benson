# Local OneJev helper for Benson

Runs the **official [OmniJev/OneJev1.6-0.8B](https://huggingface.co/OmniJev/OneJev1.6-0.8B)** checkpoint on this
computer (full multimodal model, ~1.7 GB safetensors, BF16) and serves the System One API that Benson's helper
model uses (`POST /v1/systemone`).

Benson uses the helper model for:

- deciding whether speech is addressed to Benson (open-mic side talk and "go to sleep"),
- judging whether a sentence with the wake word was said *to* Benson or *about* it,
- screening web page text for prompt injection,
- picking the right accessibility element or button.

## What runs here

- **The real model:** `AutoModelForMultimodalLM` / `AutoProcessor` from Hugging Face Transformers load
  `OmniJev/OneJev1.6-0.8B` unchanged from `%LOCALAPPDATA%\Benson\Models\OneJev\OneJev1.6-0.8B` (model.safetensors,
  config, tokenizer, chat template). Nothing is re-exported or quantized; the vision tower is included.
- **Same prompts as training:** `onejev_prompt.py` is a port of Flide's `flide_onejev` prompt/format code
  (Apache-2.0): `onejev-labels-v2` template, A..Z plus two-letter answer slots (256 slots), `noul`, `choice`, and
  `score` answers read from the output head's logits at the last prompt token, temperature 1.0 (or
  `calibration.json` if one is placed beside the weights).
- **Images:** `media` items as data URLs referenced with `<image:N>` in the state are passed through the model's
  own Qwen3.5 image processor. Videos are not handled by this small server. `box` questions are not part of this
  model's Flide format and get a `found: false` placeholder (Benson falls back to its normal UIA/OCR lookup).
- **CPU:** PyTorch runs on the CPU (BF16); no GPU is needed. On the reference 8-core Ryzen 9 8945HS one question
  of ~200 tokens takes about 0.5 s and two batched questions about 1.0 s; the model loads in ~2 s.

## Benson runs it for you

Choose **Settings → Helper model → OneJev (local)**. Nothing needs to be running beforehand:

- **Started with Benson:** Benson launches this server as a hidden child process at startup and again whenever a
  session wakes, on the URL saved in Settings (default `http://127.0.0.1:8000/v1/systemone`).
- **Idle = no model in RAM:** after 60 s without a helper request the model is unloaded from memory and reloaded
  on the next request (~2 s, or immediately when a session wakes and prewarms it). After 5 minutes idle the
  sidecar process exits; Benson starts it again when needed. Quitting Benson stops the server it started.
- **In the event log:** every helper call is logged with its kind, answer (probabilities, chosen control or box),
  tokens and latency, or the failure (for example when the sidecar is still starting). The server's own
  `Loaded…` / `unloaded…` / `listening…` lines are forwarded to the same log
  (`%LOCALAPPDATA%\Benson\Logs\events.log`, carried across restarts).
- **One copy of everything:** the official model lives in
  `%LOCALAPPDATA%\Benson\Models\OneJev\OneJev1.6-0.8B`, the Python environment in
  `%LOCALAPPDATA%\Benson\Runtime\onejev\venv`; scripts ship under `Resources\OneJev`. If missing on a new PC,
  Benson creates/downloads them once (~1.7 GB model, torch + transformers).

## Manual start (optional)

```powershell
cd tools\onejev-local
.\start.ps1
```

Uses the same shared runtime folder and model as the app; first run installs torch/transformers and downloads the
official model (~1.7 GB).

## Files

| file | what it is |
| --- | --- |
| `server.py` | `/v1/systemone` HTTP bridge with answer cache, idle model unload/exit |
| `onejev_prompt.py` | OneJev prompt rendering and slot readout (port of Flide's `flide_onejev`, Apache-2.0) |
| `download_model.py` | downloads `OmniJev/OneJev1.6-0.8B` into `%LOCALAPPDATA%\Benson\Models\OneJev\OneJev1.6-0.8B` |
| `start.ps1` | manual Windows launcher |
| `NOTICE`, `LICENSES.md`, `LICENSE` | attribution and licences |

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

With an image: put `"photo": "<image:1>"` in the state and
`"media": [{"type": "image", "data": "data:image/jpeg;base64,..."}]` in the request.
`GET /health` and `GET /v1/models` are there too.
