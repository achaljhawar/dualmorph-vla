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


def _open_cache(cache_root: Path, embodiment: str, key: str) -> None:
    out = Path(cache_root) / embodiment
    out.mkdir(parents=True, exist_ok=True)
    manifest = out / "manifest.json"
    if manifest.exists() and json.loads(manifest.read_text())["key"] != key:
        raise ValueError(f"{out} was built with another key; use a fresh cache_root")
    manifest.write_text(json.dumps({"key": key}))


def encode_views(frames: np.ndarray, encode: Encoder, batch: int = 64) -> np.ndarray:
    """(T, V, H, W, 3) uint8 RGB -> (T, V, 64, 960) bf16 bits (uint16), one view at a time."""
    views = []
    for v in range(frames.shape[1]):
        imgs = frames[:, v]
        feats = [torch.as_tensor(encode(imgs[i : i + batch])) for i in range(0, len(imgs), batch)]
        views.append(torch.cat(feats).to("cpu", torch.bfloat16))
    return torch.stack(views, 1).view(torch.uint16).numpy()


def write_episode(cache_root: Path, embodiment: str, task: str, episode_id: str, arr: np.ndarray, key: str) -> None:
    """Store one episode's encoded views where FeatureCache(cache_root, embodiment, key) reads them."""
    _open_cache(cache_root, embodiment, key)
    path = _episode_path(cache_root, embodiment, task, episode_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.npy")
    np.save(tmp, arr)
    os.replace(tmp, path)  # atomic: an interrupted build never leaves a partial episode


def build_cache(
    embodiment: str, data_root: Path, cache_root: Path, encode: Encoder, key: str, batch: int = 64
) -> None:
    """Encode every frame of every episode (all splits). Resumable: finished episodes are skipped."""
    _open_cache(cache_root, embodiment, key)
    cams = EMBODIMENTS[embodiment].camera_keys
    for task, eps in list_episodes(embodiment, data_root).items():
        for e in eps:
            if _episode_path(cache_root, embodiment, task, e).exists():
                continue
            ep = read_episode(embodiment, data_root, task, e)
            frames = np.stack([np.stack([decode_frame(b, embodiment) for b in ep.frames[c]]) for c in cams], 1)
            write_episode(cache_root, embodiment, task, e, encode_views(frames, encode, batch), key)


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
