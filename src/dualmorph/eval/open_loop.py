"""Open-loop error (01a §5, secondary metric; §6 render-gap check): MSE between the ODE-integrated
action chunk and the recorded actions on held-out frames, over K fixed noise draws per frame.

Lever 07: computes the VLM prefix K/V once per batch and reuses it across all K noise draws
(exact 0.00e+00 diff, ~1.56x faster at K=8). Lever 16b: supports configurable Euler step count.
"""

from __future__ import annotations

from collections.abc import Sequence

import torch
from jaxtyping import Float
from torch import Tensor

from dualmorph.config import EMBODIMENTS, H_MAX, Embodiment
from dualmorph.models.flow import euler
from dualmorph.models.policy import Policy
from dualmorph.rng import openloop_noise
from dualmorph.trainer import StepBatch


def open_loop_errors(
    policy: Policy,
    e: Embodiment,
    batch: StepBatch,
    frame_keys: Sequence[str],
    k: int = 8,
    seed: int = 0,
    steps: int = 10,
) -> Float[Tensor, "k b"]:
    """MSE (normalized units) of the executed part of each frame's chunk (its first exec_horizon actions,
    what a rollout runs) under each of k draws. Report the mean and the min over draws."""
    b = batch.state.shape[0]
    if len(frame_keys) != b:
        raise ValueError(f"frame_keys has {len(frame_keys)} entries for a batch of {b}")
    h, x, da = EMBODIMENTS[e].horizon, EMBODIMENTS[e].exec_horizon, EMBODIMENTS[e].action_dim
    dev = batch.state.device
    mask = batch.time_mask[:, :x, None].expand(-1, -1, da)
    eval_time_mask = torch.zeros(b, H_MAX, dtype=torch.bool, device=dev)
    eval_time_mask[:, :h] = True
    out = []
    with torch.inference_mode(), torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
        kv, valid = policy.prefix_kv(batch.prefix)
        for j in range(k):
            a0 = openloop_noise(seed, j, frame_keys, H_MAX, da).to(dev)
            pred = euler(lambda a, tau: policy.velocity(e, kv, valid, batch.state, a, tau, eval_time_mask), a0, steps)[
                :, :x
            ]
            sq = torch.where(mask, (pred.float() - batch.actions[:, :x].float()) ** 2, 0.0)
            out.append(sq.sum((1, 2)) / mask.sum((1, 2)).clamp(min=1))
    return torch.stack(out)
