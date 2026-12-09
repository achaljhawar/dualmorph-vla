"""Open-loop error (01a §5, secondary metric; §6 render-gap check): MSE between the ODE-integrated
action chunk and the recorded actions on held-out frames, over K fixed noise draws per frame."""

from __future__ import annotations

from collections.abc import Sequence

import torch
from jaxtyping import Float
from torch import Tensor

from dualmorph.config import EMBODIMENTS, H_MAX, Embodiment
from dualmorph.models.policy import Policy
from dualmorph.rng import openloop_noise
from dualmorph.trainer import StepBatch


def open_loop_errors(
    policy: Policy, e: Embodiment, batch: StepBatch, frame_keys: Sequence[str], k: int = 8, seed: int = 0
) -> Float[Tensor, "k b"]:
    """Masked MSE (normalized units) of each frame's chunk under each of k draws. Report the mean and
    the min over draws; padded steps past an episode's end do not count."""
    b = batch.state.shape[0]
    if len(frame_keys) != b:
        raise ValueError(f"frame_keys has {len(frame_keys)} entries for a batch of {b}")
    h, da = EMBODIMENTS[e].horizon, EMBODIMENTS[e].action_dim
    dev = batch.state.device
    mask = batch.time_mask[:, :h, None].expand(-1, -1, da)
    out = []
    for j in range(k):
        a0 = openloop_noise(seed, j, frame_keys, H_MAX, da).to(dev)
        with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
            pred = policy.predict_chunk(e, batch.prefix, batch.state, a0)
        sq = torch.where(mask, (pred.float() - batch.actions[:, :h].float()) ** 2, 0.0)
        out.append(sq.sum((1, 2)) / mask.sum((1, 2)).clamp(min=1))
    return torch.stack(out)
