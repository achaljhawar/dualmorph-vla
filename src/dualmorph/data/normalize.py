"""Per-embodiment quantile action normalization: [q01, q99] -> [-1, 1] (01 §6 Phase 1, invariant #11)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

EPS = 1e-6  # minimum fitted range; narrower dimensions are treated as constant


@dataclass(frozen=True)
class QuantileStats:
    q01: np.ndarray
    q99: np.ndarray

    @classmethod
    def fit(cls, actions: np.ndarray) -> QuantileStats:
        """actions: (N, D) training-split actions of one embodiment.

        Binary dimensions (the gripper: at most two distinct values) use their min and max, so a
        state that occurs in under 1% of frames is not quantiled away into a constant.
        """
        q01, q99 = np.quantile(actions, [0.01, 0.99], axis=0)
        binary = np.array([np.unique(col).size <= 2 for col in actions.T])
        q01 = np.where(binary, actions.min(axis=0), q01)
        q99 = np.where(binary, actions.max(axis=0), q99)
        return cls(q01=q01, q99=q99)


def _span(stats: QuantileStats) -> tuple[np.ndarray, np.ndarray]:
    width = stats.q99 - stats.q01
    const = width < EPS
    return np.where(const, 1.0, width), const


def encode(a: np.ndarray, stats: QuantileStats) -> np.ndarray:
    width, const = _span(stats)
    return np.where(const, 0.0, np.clip(2.0 * (a - stats.q01) / width - 1.0, -1.0, 1.0))


def decode(y: np.ndarray, stats: QuantileStats) -> np.ndarray:
    width, const = _span(stats)
    return np.where(const, stats.q01, (y + 1.0) / 2.0 * width + stats.q01)
