#!/usr/bin/env python3
"""Downloads the official OmniJev/OneJev1.6-0.8B checkpoint (the full multimodal model, ~1.7 GB).

Default destination: %LOCALAPPDATA%\\Benson\\Models\\OneJev\\OneJev1.6-0.8B on Windows,
~/.local/share/Benson/Models/OneJev/OneJev1.6-0.8B elsewhere. Source: https://huggingface.co/OmniJev/OneJev1.6-0.8B
(Apache-2.0).
"""
from __future__ import annotations

import argparse
import os
import sys

HF_REPO = "OmniJev/OneJev1.6-0.8B"
FILES = ["*.json", "*.safetensors", "*.jinja", "*.txt", "README.md", ".gitattributes"]


def default_model_dir() -> str:
    if os.name == "nt":
        base = os.environ.get("LOCALAPPDATA") or os.path.join(os.path.expanduser("~"), "AppData", "Local")
        return os.path.join(base, "Benson", "Models", "OneJev", "OneJev1.6-0.8B")
    return os.path.join(os.path.expanduser("~"), ".local", "share", "Benson", "Models", "OneJev", "OneJev1.6-0.8B")


def main() -> int:
    parser = argparse.ArgumentParser(description="Download the official OmniJev/OneJev1.6-0.8B model for Benson")
    parser.add_argument("--model-dir", default=default_model_dir(), help="where the model files go")
    args = parser.parse_args()
    model_dir = args.model_dir
    weight = os.path.join(model_dir, "model.safetensors")
    config = os.path.join(model_dir, "config.json")
    if os.path.isfile(weight) and os.path.isfile(config):
        print(f"Already downloaded: {model_dir}")
        return 0
    os.makedirs(model_dir, exist_ok=True)
    print(f"Downloading {HF_REPO} (~1.7 GB) to {model_dir} ...")
    sys.stdout.flush()
    from huggingface_hub import snapshot_download

    snapshot_download(repo_id=HF_REPO, local_dir=model_dir, allow_patterns=FILES)
    if not os.path.isfile(weight):
        print("Download finished but model.safetensors is missing.", file=sys.stderr)
        return 1
    print("Done.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
