"""Held-out episodes for open-loop metrics (01 §7.5): 5% per task, a pure function of episode IDs.

No seed enters the split, so every condition and every seed sees the same held-out list.
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

HELDOUT_FRAC = 0.05


@dataclass(frozen=True)
class Split:
    train: dict[str, tuple[str, ...]]
    heldout: dict[str, tuple[str, ...]]

    def fingerprint(self) -> str:
        """Logged at step 0 of every run; equal fingerprints mean identical train and held-out lists."""
        parts = [f"{side}:{t}/{e}" for side, d in (("train", self.train), ("heldout", self.heldout))
                 for t in sorted(d) for e in d[t]]
        blob = "\n".join(parts)
        return hashlib.sha256(blob.encode()).hexdigest()[:16]


def _rank(task: str, episode: str) -> str:
    """Order-free and seed-free: a hash of the IDs alone decides which episodes are held out."""
    return hashlib.sha256(f"{task}/{episode}".encode()).hexdigest()


def split_episodes(episodes_by_task: Mapping[str, Sequence[str]], frac: float = HELDOUT_FRAC) -> Split:
    train, heldout = {}, {}
    for task, eps in episodes_by_task.items():
        ranked = sorted(eps, key=lambda e: _rank(task, e))
        k = max(1, math.ceil(frac * len(ranked)))
        heldout[task] = tuple(sorted(ranked[:k]))
        train[task] = tuple(sorted(ranked[k:]))
    return Split(train=train, heldout=heldout)
