"""Iconclass codes for images.

Usage: python -m lermolieff.predict --head head.pt IMAGE [IMAGE ...]
The encoder is the one the head was trained on (read from head.pt). Prints one JSON line per image: file, codes (UTF-8).
An image that cannot be opened is reported on stderr, printed with "error" instead of "codes", and the others go on; the exit
status is then 1.
"""

from __future__ import annotations

import argparse
import json
import sys

import torch

from .encoders import ENCODERS, feature_config, load_encoder, open_image
from .head import Head


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--head", required=True)
    ap.add_argument("--threshold", type=float)
    ap.add_argument("images", nargs="+")
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    head = Head(a.head, dev)
    name = next((n for n in ENCODERS if feature_config(n) == head.feature_config), None)
    if name is None:
        sys.exit(f"{a.head}: trained on {head.feature_config!r}, which this version of lermolieff does not know "
                 f"(it knows {', '.join(feature_config(n) for n in ENCODERS)})")
    features = load_encoder(name, dev)
    out = open(sys.stdout.fileno(), "w", encoding="utf-8", closefd=False)  # names in codes are not ASCII; the console may be
    failed = 0
    for i in range(0, len(a.images), 16):
        images, files = [], []
        for f in a.images[i:i + 16]:
            try:
                images.append(open_image(f))
                files.append(f)
            except Exception as e:  # unreadable, truncated, too large: report it and go on with the others
                failed += 1
                print(f"{f}: {type(e).__name__}: {e}", file=sys.stderr)
                print(json.dumps({"file": f, "error": f"{type(e).__name__}: {e}"}, ensure_ascii=False), file=out, flush=True)
        if not images:
            continue
        codes = head.predict(features(images).astype("float32"), a.threshold)
        for f, c in zip(files, codes, strict=True):
            print(json.dumps({"file": f, "codes": c}, ensure_ascii=False), file=out, flush=True)
    if failed:
        sys.exit(1)

if __name__ == "__main__":
    main()
