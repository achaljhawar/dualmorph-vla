"""Training-split loaders. dualmorph.eval must never import this module (.importlinter).

TrainingSet is the only way training code reaches episodes, and it sees Split.train only.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from dualmorph.data.features import FeatureCache
from dualmorph.data.episodes import Episode, list_episodes, read_episode
from dualmorph.data.frames import frame_batch
from dualmorph.data.normalize import QuantileStats
from dualmorph.data.splits import split_episodes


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

    def batch(
        self, indices: np.ndarray, features: FeatureCache | None = None, *, compact_views: bool = False
    ) -> dict:
        frames = [(self._episodes[self._episode[i]], int(self._t[i])) for i in indices]
        return frame_batch(
            self.embodiment, frames, self.state_stats, self.action_stats, features, compact_views=compact_views
        )
