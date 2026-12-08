"""Frozen vision-encoder features, cached per frame and view (01a §3: 64 tokens x 960 per view, bf16).

The encoder is injected (any callable (B, H, W, 3) uint8 -> (B, 64, 960)), so data code never imports models.
A cache is valid only for the key it was built with; the key names everything that changes the features
(model, revision, preprocessing), so a stale cache fails loudly instead of silently changing results.
"""

from __future__ import annotations

import json
import os
import re
from collections.abc import Callable
from pathlib import Path

import numpy as np
import torch

from dualmorph.config import EMBODIMENTS
from dualmorph.data.episodes import list_episodes, read_episode
from dualmorph.data.images import decode_frame

Encoder = Callable[[np.ndarray], "np.ndarray | torch.Tensor"]


def _episode_path(cache_root: Path, embodiment: str, task: str, episode_id: str) -> Path:
    return Path(cache_root) / embodiment / re.sub(r"[^A-Za-z0-9_]+", "_", task) / f"{episode_id}.npy"


def build_cache(
    embodiment: str, data_root: Path, cache_root: Path, encode: Encoder, key: str, batch: int = 64
) -> None:
    """Encode every frame of every episode (all splits). Resumable: finished episodes are skipped."""
    out = Path(cache_root) / embodiment
    out.mkdir(parents=True, exist_ok=True)
    manifest = out / "manifest.json"
    if manifest.exists() and json.loads(manifest.read_text())["key"] != key:
        raise ValueError(f"{out} was built with another key; use a fresh cache_root")
    manifest.write_text(json.dumps({"key": key}))
    for task, eps in list_episodes(embodiment, data_root).items():
        for e in eps:
            path = _episode_path(cache_root, embodiment, task, e)
            if path.exists():
                continue
            ep = read_episode(embodiment, data_root, task, e)
            views = []
            for cam in EMBODIMENTS[embodiment].camera_keys:
                imgs = np.stack([decode_frame(b, embodiment) for b in ep.frames[cam]])
                feats = [torch.as_tensor(encode(imgs[i : i + batch])) for i in range(0, len(imgs), batch)]
                views.append(torch.cat(feats).to("cpu", torch.bfloat16))
            arr = torch.stack(views, 1).view(torch.uint16).numpy()  # (T, V, 64, 960) bf16 bits
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(".tmp.npy")
            np.save(tmp, arr)
            os.replace(tmp, path)  # atomic: an interrupted build never leaves a partial episode


class FeatureCache:
    def __init__(self, cache_root: Path, embodiment: str, key: str) -> None:
        self.root, self.embodiment = Path(cache_root), embodiment
        built = json.loads((self.root / embodiment / "manifest.json").read_text())["key"]
        if built != key:
            raise ValueError(f"stale feature cache: built with {built!r}, expected {key!r}")
        self._maps: dict[Path, np.ndarray] = {}

    def get(self, task: str, episode_id: str, t: int) -> torch.Tensor:
        """(V, 64, 960) bf16 for frame t, views in EMBODIMENTS[embodiment].camera_keys order."""
        path = _episode_path(self.root, self.embodiment, task, episode_id)
        if path not in self._maps:
            self._maps[path] = np.load(path, mmap_mode="r")
        return torch.from_numpy(np.array(self._maps[path][t])).view(torch.bfloat16)
