"""Training-split loaders. dualmorph.eval must never import this module (.importlinter).

TrainingSet is the only way training code reaches episodes, and it sees Split.train only.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import torch

from dualmorph.config import EMBODIMENTS, H_MAX
from dualmorph.data.chunks import make_chunk
from dualmorph.data.features import FeatureCache
from dualmorph.data.episodes import Episode, list_episodes, read_episode
from dualmorph.data.normalize import QuantileStats, encode
from dualmorph.data.splits import split_episodes


def _phrasing(ep: Episode, t: int) -> str:
    """Seed-free and condition-free: a hash of (task, episode, frame) picks one of the seen phrasings."""
    h = int(hashlib.sha256(f"{ep.task}/{ep.episode_id}/{t}".encode()).hexdigest(), 16)
    return ep.instructions[h % len(ep.instructions)]


V_MAX = max(e.n_views for e in EMBODIMENTS.values())  # view slots per sample; unused slots are masked


class TrainingSet:
    """A flat frame index over one embodiment's training episodes (feeds sampler.paired_batches)."""

    def __init__(self, embodiment: str, root: Path) -> None:
        self.embodiment = embodiment
        split = split_episodes(list_episodes(embodiment, root))
        self.fingerprint = split.fingerprint()
        refs = [(task, ep) for task in sorted(split.train) for ep in split.train[task]]
        self._episodes: list[Episode] = []
        for t, e in refs:
            ep = read_episode(embodiment, root, t, e)
            self._episodes.append(Episode(ep.embodiment, ep.task, ep.episode_id, ep.instructions, ep.state, ep.actions, {}))
        lengths = [len(ep.actions) for ep in self._episodes]
        self._episode = np.repeat(np.arange(len(lengths)), lengths)
        self._t = np.concatenate([np.arange(n) for n in lengths])
        # Fitted on training frames only; saved with the checkpoint for decoding at eval time.
        self.state_stats = QuantileStats.fit(np.concatenate([ep.state for ep in self._episodes]))
        self.action_stats = QuantileStats.fit(np.concatenate([ep.actions for ep in self._episodes]))

    def __len__(self) -> int:
        return len(self._episode)

    def frame_of(self, i: int) -> tuple[str, str, int]:
        ep = self._episodes[self._episode[i]]
        return ep.task, ep.episode_id, int(self._t[i])

    def episode_of(self, i: int) -> tuple[str, str]:
        return self.frame_of(i)[:2]

    def batch(self, indices: np.ndarray, features: FeatureCache | None = None) -> dict:
        state, actions, time_mask, instruction = [], [], [], []
        for i in indices:
            ep, t = self._episodes[self._episode[i]], int(self._t[i])
            chunk, mask = make_chunk(ep.actions, t, self.embodiment)
            # normalize first, then zero the padding: encode(0) is not 0
            actions.append(np.where(mask[:, None], encode(chunk, self.action_stats), 0.0))
            state.append(encode(ep.state[t], self.state_stats))
            time_mask.append(mask)
            instruction.append(_phrasing(ep, t))
        out = {
            "state": np.stack(state).astype(np.float32),
            "actions": np.stack(actions).astype(np.float32).reshape(len(indices), H_MAX, -1),
            "time_mask": np.stack(time_mask),
            "instruction": instruction,
            "view_mask": np.tile(np.arange(V_MAX) < EMBODIMENTS[self.embodiment].n_views, (len(indices), 1)),
        }
        if features is not None:
            out["features"] = torch.zeros((len(indices), V_MAX, 64, 960), dtype=torch.bfloat16)
            for row, i in enumerate(indices):
                task, ep, t = self.frame_of(int(i))
                f = features.get(task, ep, t)
                out["features"][row, : len(f)] = f
        return out
