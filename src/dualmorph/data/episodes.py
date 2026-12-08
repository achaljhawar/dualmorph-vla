"""Episode readers: one raw dataset episode -> aligned arrays, for any split.

Alignment contract: actions[t] is the action taken at frame t, and frames/state are those observed at t.
Frames stay encoded; decode them with dualmorph.data.images.decode_frame.
Training code reaches episodes only through dualmorph.data.loaders, which applies the held-out split.
"""

from __future__ import annotations

import functools
import json
from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np
import pyarrow.compute as pc
import pyarrow.parquet as pq

from dualmorph.config import EMBODIMENTS, ROBOTWIN_TASKS

ROBOTWIN_SETTING = "aloha-agilex_clean_50"


@dataclass(frozen=True)
class Episode:
    embodiment: str
    task: str
    episode_id: str
    instructions: tuple[str, ...]
    state: np.ndarray  # (T, state_dim) float32
    actions: np.ndarray  # (T, action_dim) float32
    frames: dict[str, list[bytes]]  # camera key -> T encoded frames


def _read_robotwin(root: Path, task: str, episode_id: str) -> Episode:
    d = root / task / ROBOTWIN_SETTING
    with h5py.File(d / "data" / f"{episode_id}.hdf5") as f:
        qpos = np.asarray(f["joint_action/vector"], dtype=np.float32)
        frames = {c: [bytes(b) for b in np.asarray(f[f"observation/{c}/rgb"])[:-1]]
                  for c in EMBODIMENTS["aloha"].camera_keys}
    seen = json.loads((d / "instructions" / f"{episode_id}.json").read_text())["seen"]
    # Day 0: action(t) == qpos(t+1); the last frame has no next action and is dropped.
    return Episode("aloha", task, episode_id, tuple(seen), qpos[:-1], qpos[1:], frames)


@functools.cache
def _libero_files(root: Path) -> dict[int, Path]:
    """episode_index -> the data file holding it, found by scanning the files themselves.

    Day 1: the HuggingFaceVLA/libero download was re-sharded after meta was written. meta's
    data/file_index points to 69 files (there are 377) and "index" restarts in every file, so neither
    locates an episode. Each episode does sit in exactly one file.
    """
    where = {}
    for f in sorted((root / "data").glob("chunk-*/file-*.parquet")):
        for e in set(pq.read_table(f, columns=["episode_index"]).column(0).to_pylist()):
            where[e] = f
    return where


def _read_libero(root: Path, task: str, episode_id: str) -> Episode:
    k = int(episode_id)
    meta = pq.read_table(root / "meta" / "episodes", columns=["episode_index", "tasks"]).to_pylist()
    row = next(m for m in meta if m["episode_index"] == k)
    path = _libero_files(root)[k]
    t = pq.read_table(path, filters=[("episode_index", "=", k)])
    t = t.take(pc.sort_indices(t, [("frame_index", "ascending")]))  # type: ignore[arg-type]
    cams = EMBODIMENTS["franka"].camera_keys
    frames = {c: [cell["bytes"] for cell in t.column(c).to_pylist()] for c in cams}
    state = np.asarray(t.column("observation.state").to_pylist(), dtype=np.float32)
    actions = np.asarray(t.column("action").to_pylist(), dtype=np.float32)  # already aligned per frame
    return Episode("franka", task, episode_id, tuple(row["tasks"]), state, actions, frames)


def list_episodes(embodiment: str, root: Path) -> dict[str, tuple[str, ...]]:
    """task -> episode IDs: the input to dualmorph.data.splits.split_episodes."""
    root = Path(root)
    if embodiment == "aloha":  # only the pinned task set; dropped tasks may still be on disk
        out = {}
        for task in ROBOTWIN_TASKS:
            data = root / task / ROBOTWIN_SETTING / "data"
            if data.is_dir():
                out[task] = tuple(sorted(f.stem for f in data.glob("episode*.hdf5")))
        return out
    if embodiment == "franka":
        groups: dict[str, list[str]] = {}
        for m in pq.read_table(root / "meta" / "episodes", columns=["episode_index", "tasks"]).to_pylist():
            groups.setdefault(m["tasks"][0], []).append(str(m["episode_index"]))
        return {t: tuple(sorted(eps)) for t, eps in groups.items()}
    raise NotImplementedError(embodiment)


def read_episode(embodiment: str, root: Path, task: str, episode_id: str) -> Episode:
    if embodiment == "aloha":
        return _read_robotwin(Path(root), task, episode_id)
    if embodiment == "franka":
        return _read_libero(Path(root), task, episode_id)
    raise NotImplementedError(embodiment)
