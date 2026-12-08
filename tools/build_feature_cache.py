"""Build the frozen-vision feature cache (01a §3) for one or both embodiments. Resumable.

  .venv/bin/python tools/build_feature_cache.py [franka] [aloha]
Writes data/features/<embodiment>/<task>/<episode>.npy, (T, V, 64, 960) bf16 bits, plus manifest.json.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

from dualmorph.data.features import build_cache
from dualmorph.models.vision import FrozenVision, feature_key

ROOT = Path(__file__).resolve().parents[1]
DATA = {"franka": ROOT / "data/libero_hfvla", "aloha": ROOT / "data/robotwin/extracted"}
CACHE = ROOT / "data/features"

if __name__ == "__main__":
    enc = FrozenVision("cuda")
    for emb in sys.argv[1:] or ["aloha", "franka"]:
        t0 = time.time()
        build_cache(emb, DATA[emb], CACHE, enc.encode, key=feature_key(), batch=128)
        print(f"{emb} done in {time.time() - t0:.0f}s", flush=True)
