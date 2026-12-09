"""Flow-matching math (01 §4): A_tau = (1 - tau) A_0 + tau A_1, target velocity A_1 - A_0.

tau runs from noise (0) to data (1). LeRobot's SmolVLA uses the reverse direction; the
differential tests in tests/test_reference.py map between the two.
"""

from __future__ import annotations

from collections.abc import Callable

import torch
from jaxtyping import Bool, Float
from torch import Tensor

Velocity = Callable[[Float[Tensor, "b h d"], Float[Tensor, " b"]], Float[Tensor, "b h d"]]


def interpolate(
    a0: Float[Tensor, "b h d"], a1: Float[Tensor, "b h d"], tau: Float[Tensor, " b"]
) -> Float[Tensor, "b h d"]:
    """A_tau = (1 - tau) A_0 + tau A_1: noise at tau = 0, data at tau = 1."""
    t = tau[:, None, None]
    return (1 - t) * a0 + t * a1


def euler(v: Velocity, a0: Float[Tensor, "b h d"], steps: int = 10) -> Float[Tensor, "b h d"]:
    """Integrate dA/dtau = v(A, tau) from tau = 0 to 1 with `steps` forward-Euler steps."""
    dt = 1.0 / steps
    a = a0
    for i in range(steps):
        tau = torch.full((a.shape[0],), i * dt, dtype=a.dtype, device=a.device)
        a = a + dt * v(a, tau)
    return a


def fm_loss(
    v: Float[Tensor, "b h d"],
    a0: Float[Tensor, "b h d"],
    a1: Float[Tensor, "b h d"],
    time_mask: Bool[Tensor, "b h"],
) -> Float[Tensor, " b"]:
    """Per-sample flow-matching loss: mean squared velocity error over valid (time x dim) entries.

    Padded timesteps are selected out with torch.where (a NaN or inf there cannot leak in), so an
    embodiment with a shorter horizon or fewer action dims gets the same loss for the same per-entry error.
    """
    m = time_mask[:, :, None]
    sq = torch.where(m, (v - (a1 - a0)) ** 2, torch.zeros((), dtype=v.dtype, device=v.device))
    return sq.sum(dim=(1, 2)) / (time_mask.sum(dim=1).to(v.dtype) * v.shape[2])
