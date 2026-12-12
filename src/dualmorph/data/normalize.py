"""Per-embodiment normalization: (x - mean) / std of the training split, and nothing clipped
(01a amendment, 2026-12-12; was [q01, q99] -> [-1, 1] with a clip).

Why: the quantile range squeezed most ALOHA joints 1.3-4x more than SmolVLA's mean/std, so the same
normalized error cost that much more in radians, and the clip changed real demo actions (recorded
qpos replays: 102/110 raw, 86/110 clipped). With both changed (and two more fixes), a 3-task ALOHA
model's error on its own demos fell from 0.031-0.038 to 0.008-0.013 rad.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

EPS = 1e-6  # minimum fitted std; narrower dimensions are treated as constant
MIN_STD = 1e-3  # a dimension with EPS <= std < MIN_STD would turn tiny sim deviations into huge unclipped inputs


@dataclass(frozen=True)
class NormStats:
    mean: np.ndarray
    std: np.ndarray

    @classmethod
    def fit(cls, x: np.ndarray) -> NormStats:
        """x: (N, D) training-split states or actions of one embodiment. Refuses near-constant dimensions:
        nothing is clipped, so they must be constant (treated as such) or clearly varying (smallest real
        std: 0.014, Franka gripper)."""
        mean, std = x.mean(axis=0, dtype=np.float64), x.std(axis=0, dtype=np.float64)
        narrow = np.flatnonzero((std >= EPS) & (std < MIN_STD))
        if narrow.size:
            raise ValueError(f"dimensions {narrow.tolist()} barely vary (std {std[narrow].tolist()}); "
                             "unclipped normalization would blow them up")
        return cls(mean=mean, std=std)


def _scale(stats: NormStats) -> tuple[np.ndarray, np.ndarray]:
    const = stats.std < EPS
    return np.where(const, 1.0, stats.std), const


def encode(a: np.ndarray, stats: NormStats) -> np.ndarray:
    std, const = _scale(stats)
    return np.where(const, 0.0, (a - stats.mean) / std)


def decode(y: np.ndarray, stats: NormStats) -> np.ndarray:
    std, const = _scale(stats)
    return np.where(const, stats.mean, y * std + stats.mean)
