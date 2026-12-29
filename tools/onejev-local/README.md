# Local OneJev helper for Benson

Runs the text part of [OneJev1.6-0.8B](https://huggingface.co/OmniJev/OneJev1.6-0.8B) on this computer and serves
the System One API that Benson's helper model uses (`POST /v1/systemone`).

Benson uses the helper model for:

- deciding whether speech is addressed to Benson (open-mic side talk and "go to sleep"),
- judging whether a sentence with the wake word was said *to* Benson or *about* it,
- screening web page text for prompt injection,
- picking the right accessibility element or button.

## Start it

```powershell
cd tools\onejev-local
.\start.ps1
```

The first run creates a `.venv`, installs `onnxruntime`, `tokenizers` and `numpy`, and downloads the
[int8 ONNX text-decoder export](https://huggingface.co/altertable-ai/onejev1.6-0.8b-onnx-int8) (~1 GB) into `model/`.
After that it listens on `http://127.0.0.1:8000/v1/systemone`.

Then in Benson: **Settings → Helper model → OneJev (local)**. The server URL defaults to
`http://127.0.0.1:8000/v1/systemone`; change it if you started the server on another port or machine.
The key is optional (only needed if you put a password in front of your own reverse proxy).

This bridge runs on the CPU on Windows, Linux and macOS. It answers `noul` (yes/no) and `choice` questions; it
does **not** read images, so button grounding by a picture is skipped and Benson falls back to its normal
accessibility / OCR lookup. On a machine with a supported GPU, you can instead serve the full multimodal model with
[Flide](https://github.com/OmniJev/Flide):

```bash
uv venv -p 3.12 && source .venv/bin/activate
uv pip install flide torchvision
flide serve --model OmniJev/OneJev1.6-0.8B --host 127.0.0.1 --port 8000
```

Point Benson at the same `/v1/systemone` URL. Flide adds `box` (visual grounding) and image/video questions.

## Files

| file | what it is |
| --- | --- |
| `server.py` | the small `/v1/systemone` HTTP bridge |
| `onejev_onnx.py` | OneJev's prompt and readout, from the ONNX export package (Apache-2.0) |
| `download_model.py` | downloads `model.onnx` and `tokenizer.json` from Hugging Face |
| `start.ps1` | Windows launcher: creates the venv, installs, downloads, serves |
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

`GET /health` and `GET /v1/models` are there too.
