#!/usr/bin/env python3
"""Downloads the OneJev1.6-0.8B ONNX int8 text-decoder export into ./model.

Source: https://huggingface.co/altertable-ai/onejev1.6-0.8b-onnx-int8 (Apache-2.0, see NOTICE and LICENSES.md).
The two files are about 1.0 GB in total.
"""
from __future__ import annotations

import os
import sys
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = "https://huggingface.co/altertable-ai/onejev1.6-0.8b-onnx-int8/resolve/main"
FILES = [
    ("model/tokenizer.json", "tokenizer.json", 20_000_000),
    ("model/model.onnx", "model.onnx", 1_100_000_000),
]


def download(remote: str, dest: str, expected_min: int, expected_max: int) -> None:
    url = f"{BASE}/{remote}"
    tmp = dest + ".part"
    req = urllib.request.Request(url, headers={"User-Agent": "benson-onejev-local/1.0"})
    with urllib.request.urlopen(req) as resp, open(tmp, "wb") as out:
        total = int(resp.headers.get("Content-Length") or 0)
        done = 0
        last = -1
        while True:
            chunk = resp.read(1024 * 1024)
            if not chunk:
                break
            out.write(chunk)
            done += len(chunk)
            if total:
                pct = done * 100 // total
                if pct >= last + 5:
                    last = pct
                    sys.stdout.write(f"\r  {os.path.basename(dest)}: {pct:3d}% ({done / 1048576:.0f}/{total / 1048576:.0f} MB)")
                    sys.stdout.flush()
    sys.stdout.write("\n")
    size = os.path.getsize(tmp)
    if not expected_min <= size <= expected_max:
        os.remove(tmp)
        raise RuntimeError(f"{dest} has an unexpected size ({size} bytes)")
    os.replace(tmp, dest)


def main() -> int:
    model_dir = os.path.join(HERE, "model")
    os.makedirs(model_dir, exist_ok=True)
    for remote, name, expected in FILES:
        dest = os.path.join(model_dir, name)
        if os.path.isfile(dest) and os.path.getsize(dest) > 1_000_000:
            print(f"Already downloaded: {dest}")
            continue
        print(f"Downloading {remote} -> {dest}")
        download(remote, dest, expected // 2, expected * 2)
    print("Done. Start the server with: python server.py")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
