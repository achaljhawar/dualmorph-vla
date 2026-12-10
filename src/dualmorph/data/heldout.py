"""Held-out frames for the open-loop metric and the render-gap check (01a §5-§6).

Sees Split.heldout only and never fits anything: normalization uses the checkpoint's training stats.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

import numpy as np

from dualmorph.data.episodes import Episode, list_episodes, read_episode
from dualmorph.data.features import FeatureCache
from dualmorph.data.frames import frame_batch
from dualmorph.data.normalize import QuantileStats
from dualmorph.data.splits import split_episodes


class HeldOutSet:
    def __init__(
        self,
        embodiment: str,
        root: Path,
        state_stats: QuantileStats,
        action_stats: QuantileStats,
        frames: Mapping[str, int] | None = None,
        every: int = 1,
    ) -> None:
        """frames: "<task>/<episode>" -> number of leading frames to keep (e.g. a Spark replay's length);
        episodes missing from it are skipped. None keeps every frame of every held-out episode.
        every: keep frames 0, every, 2 * every, ... of each episode."""
        self.embodiment = embodiment
        self.state_stats, self.action_stats = state_stats, action_stats
        split = split_episodes(list_episodes(embodiment, root))
        self.fingerprint, heldout = split.fingerprint(), split.heldout
        self._frames: list[tuple[Episode, int]] = []
        for task in sorted(heldout):
            for e in heldout[task]:
                name = f"{task}/{e}"
                if frames is not None and name not in frames:
                    continue
                ep = read_episode(embodiment, root, task, e)
                ep = Episode(ep.embodiment, ep.task, ep.episode_id, ep.instructions, ep.state, ep.actions, {})
                n = len(ep.actions) if frames is None else min(frames[name], len(ep.actions))
                self._frames += [(ep, t) for t in range(0, n, every)]
        self.keys = [f"{ep.task}/{ep.episode_id}/{t}" for ep, t in self._frames]

    def __len__(self) -> int:
        return len(self._frames)

    def batch(
        self, indices: np.ndarray, features: FeatureCache | None = None, *, compact_views: bool = False
    ) -> dict:
        picked = [self._frames[int(i)] for i in indices]
        return frame_batch(
            self.embodiment, picked, self.state_stats, self.action_stats, features, compact_views=compact_views
        )
