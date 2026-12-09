"""What every evaluator hands a policy, and what it expects back."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, runtime_checkable

import numpy as np


@dataclass(frozen=True)
class Obs:
    images: tuple[np.ndarray, ...]  # uint8 (H, W, 3), training orientation, EMBODIMENTS[e].camera_keys order
    state: np.ndarray  # (state_dim,) raw, unnormalized
    instruction: str


@runtime_checkable  # the test suite runs beartype over dualmorph, which isinstance-checks it
class Policy(Protocol):
    def reset(self, seed: int) -> None:
        """Start an episode; seed is the evaluator's per-episode seed (episode_seed)."""
        ...

    def act(self, obs: Obs) -> np.ndarray:
        """(n, action_dim) raw actions, executed in order before the next call."""
        ...
