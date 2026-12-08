"""Training-split loaders. dualmorph.eval must never import this module (.importlinter).

TrainingSet is the only way training code reaches episodes, and it sees Split.train only.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from dualmorph.data.episodes import list_episodes, read_episode
from dualmorph.data.splits import split_episodes


class TrainingSet:
    """A flat frame index over one embodiment's training episodes (feeds sampler.paired_batches)."""

    def __init__(self, embodiment: str, root: Path) -> None:
        split = split_episodes(list_episodes(embodiment, root))
        self.fingerprint = split.fingerprint()
        self._refs = [(task, ep) for task in sorted(split.train) for ep in split.train[task]]
        lengths = [len(read_episode(embodiment, root, t, e).actions) for t, e in self._refs]
        self._episode = np.repeat(np.arange(len(self._refs)), lengths)

    def __len__(self) -> int:
        return len(self._episode)

    def episode_of(self, i: int) -> tuple[str, str]:
        return self._refs[self._episode[i]]
