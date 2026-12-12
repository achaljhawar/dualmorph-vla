"""Optimisation for one run (01 §7.1, 01a §5): static param groups, LR schedule, routing over time.

The VLM group exists from step 0 in every routing. frozen keeps its params at requires_grad=False
throughout; expert_first keeps them frozen until the switch step, so AdamW never creates state for
them before it.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import torch
from jaxtyping import Bool, Float
from torch import Tensor
from torch.optim.lr_scheduler import LambdaLR

from dualmorph.config import EMBODIMENTS, H_MAX, Embodiment, TrainConfig
from dualmorph.models.policy import Policy, PrefixInputs
from dualmorph.models.vision import freeze_
from dualmorph.optim import FusedBF16MasterAdamW
from dualmorph.rng import make_stream, make_streams, sample_flow_noise


@dataclass
class StepBatch:
    """One embodiment's model-ready sub-batch (instructions already tokenised)."""

    prefix: PrefixInputs
    state: Float[Tensor, "b ds"]
    actions: Float[Tensor, "b h da"]
    time_mask: Bool[Tensor, "b h"]


def _warmup(cfg: TrainConfig, step: int) -> float:
    """Linear warmup over warmup_frac of the run, constant, then a linear cool-down to 0 over the last
    cfg.cooldown_steps. Up to the cool-down, step k of a long run equals step k of a shorter run with the
    same warmup steps, so the pilot can branch a cool-down off any of its checkpoints.
    schedule="cosine" (overfit test only) multiplies in a cosine annealing to 0 at the last step."""
    n = cfg.warmup_steps
    f = 1.0 if n == 0 else min(1.0, (step + 1) / n)
    if cfg.optim.schedule == "cosine":
        f *= 0.5 * (1 + math.cos(math.pi * min(step, cfg.steps) / cfg.steps))
    start = cfg.steps - cfg.cooldown_steps
    if cfg.cooldown_steps and step >= start:
        f *= max(0.0, (cfg.steps - step) / cfg.cooldown_steps)
    return f


def _vlm_factor(cfg: TrainConfig, step: int) -> float:
    """expert_first: 0 before the switch, then a linear ramp from 0 over ef_ramp_steps (01 §7.1)."""
    f = _warmup(cfg, step)
    if cfg.routing != "expert_first":
        return f
    if step < cfg.switch_step:
        return 0.0
    return f * (min(1.0, (step - cfg.switch_step) / cfg.ef_ramp_steps) if cfg.ef_ramp_steps else 1.0)


def kv_mode(cfg: TrainConfig, step: int) -> str:
    """The route_kv mode at a step: expert_first is frozen before its switch step, coupled after."""
    if cfg.routing == "expert_first":
        return "frozen" if step < cfg.switch_step else "coupled"
    return cfg.routing


class Trainer:
    def __init__(self, policy: Policy, cfg: TrainConfig):
        self.policy = policy
        on_cuda = next(policy.parameters()).is_cuda
        self._policy_loss = torch.compile(policy.loss) if cfg.compile and on_cuda else policy.loss
        self.cfg = cfg
        self.step = 0
        if cfg.routing != "coupled":
            freeze_(policy.vlm)
        else:
            policy.vlm.train()  # from_pretrained loads in eval mode; match post-switch expert_first
        groups = [
            {"name": name, "params": params, "lr": cfg.optim.lr_vlm if name == "vlm" else cfg.optim.lr_expert}
            for name, params in policy.groups().items()
        ]
        self.optimizer: torch.optim.Optimizer = (
            FusedBF16MasterAdamW(groups, weight_decay=cfg.optim.weight_decay)
            if on_cuda
            else torch.optim.AdamW(groups, weight_decay=cfg.optim.weight_decay)
        )
        factors = [_vlm_factor if g["name"] == "vlm" else _warmup for g in groups]
        self.scheduler = LambdaLR(self.optimizer, [lambda s, f=f: f(cfg, s) for f in factors])
        # Flow noise: one stream per embodiment, so U-sep and its specialist draw the same (A_0, tau).
        self.streams = make_streams(cfg.seed, cfg.embodiments)
        self.diag_stream = make_stream(cfg.seed, "diag")  # H4 probe noise, never a training stream

    def _sync_vlm_trainable(self) -> None:
        """expert_first: the VLM becomes trainable from the switch step on. Idempotent and keyed on
        step >= switch_step, so the probe (which runs before train_step) and a resumed Trainer agree."""
        cfg = self.cfg
        vlm = self.policy.vlm
        if (
            cfg.routing == "expert_first"
            and self.step >= cfg.switch_step
            and not all(p.requires_grad for p in vlm.parameters())
        ):
            for p in vlm.parameters():
                p.requires_grad_(True)
            vlm.train()

    def _loss(self, e: Embodiment, b: StepBatch, a0: Tensor, tau: Tensor, mode: str) -> Tensor:
        dev = b.state.device
        # bf16 autocast on the GPU (01a §3); fp32 on CPU, where the golden and invariant tests run.
        with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
            loss_e = self._policy_loss(e, b.prefix, b.state, b.actions, b.time_mask, a0.to(dev), tau.to(dev), mode)
        return loss_e.float().mean()

    def train_step(self, batches: Mapping[Embodiment, StepBatch]) -> dict[str, Tensor]:
        """One optimiser step. Unified loss = sum of per-embodiment batch means (01a §3).

        Returns tensors only (no host sync); log them every diag_every steps.
        """
        cfg = self.cfg
        self._sync_vlm_trainable()
        mode = kv_mode(cfg, self.step)
        out: dict[str, Tensor] = {}
        for e in cfg.embodiments:
            b = batches[e]
            n = b.state.shape[0]
            if n != cfg.batch_per_embodiment:
                raise ValueError(f"{e}: batch of {n}, config says {cfg.batch_per_embodiment}")
            a0, tau = sample_flow_noise(self.streams[e], n, H_MAX, EMBODIMENTS[e].action_dim)
            out[f"loss_{e}"] = self._loss(e, b, a0, tau, mode)
        loss = torch.stack([out[f"loss_{e}"] for e in cfg.embodiments]).sum()
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        if isinstance(self.optimizer, FusedBF16MasterAdamW):
            norms, clips = self.optimizer.step_with_clip(cfg.optim.clip_norm)
            for name, norm in norms.items():
                out[f"grad_norm_{name}"] = norm
                out[f"clipped_{name}"] = clips[name]
        else:
            for g in self.optimizer.param_groups:  # clipping per param group, same threshold everywhere
                grads = [p for p in g["params"] if p.grad is not None]
                # A frozen group has no grads; clip_grad_norm_([]) would return a CPU tensor.
                norm = torch.nn.utils.clip_grad_norm_(grads, cfg.optim.clip_norm) if grads else loss.new_zeros(())
                out[f"grad_norm_{g['name']}"] = norm
                out[f"clipped_{g['name']}"] = (norm > cfg.optim.clip_norm).float()  # clip frequency, per group
            self.optimizer.step()
        self.scheduler.step()
        self.step += 1
        out["loss"] = loss
        return {k: v.detach() for k, v in out.items()}  # metrics only: no autograd history kept alive

    def probe(self, batches: Mapping[Embodiment, tuple[StepBatch, StepBatch]]) -> dict[str, Tensor]:
        """H4 raw per-layer quantities (01a §5 H4, 01 §7.6) from two dedicated diagnostic batches per
        embodiment, at the current weights. No ratios are formed here.

        Per VLM layer l, with g_e^i the gradient of embodiment e's batch-mean loss on batch i:
          h4_within_<e>  = <g_e^1, g_e^2>                  (unbiased for |E g_e|^2)
          h4_sqnorm_<e>  = (|g_e^1|^2, |g_e^2|^2)          (gradient-norm share for H1-dir)
          h4_cross       = <(g_F^1+g_F^2)/2, (g_A^1+g_A^2)/2>   (two embodiments only)
        Noise comes from the "diag" stream, drawn per embodiment in cfg order, batch 1 then batch 2.
        Gradients come from autograd.grad, so .grad, the optimizer and the training streams are
        untouched. Empty while the VLM gets no gradient (frozen; expert_first before its switch).
        """
        self._sync_vlm_trainable()
        if kv_mode(self.cfg, self.step) != "coupled":
            return {}
        layers = [list(layer.parameters()) for layer in self.policy.vlm.layers]
        flat = [p for ps in layers for p in ps]
        out: dict[str, Tensor] = {}
        means: dict[Embodiment, list[Tensor]] = {}
        for e in self.cfg.embodiments:
            g: list[list[Tensor]] = []
            for b in batches[e]:
                a0, tau = sample_flow_noise(self.diag_stream, b.state.shape[0], H_MAX, EMBODIMENTS[e].action_dim)
                grads = torch.autograd.grad(self._loss(e, b, a0, tau, "coupled"), flat, allow_unused=True)
                g.append(_per_layer(grads, layers))
            g1, g2 = g
            out[f"h4_within_{e}"] = torch.stack([x @ y for x, y in zip(g1, g2, strict=True)])
            out[f"h4_sqnorm_{e}"] = torch.stack([torch.stack([x @ x for x in gi]) for gi in g])
            means[e] = [(x + y) / 2 for x, y in zip(g1, g2, strict=True)]
        if len(means) == 2:
            m1, m2 = means.values()
            out["h4_cross"] = torch.stack([x @ y for x, y in zip(m1, m2, strict=True)])
        return {k: v.detach() for k, v in out.items()}


def _per_layer(grads: Sequence[Tensor | None], layers: Sequence[Sequence[Tensor]]) -> list[Tensor]:
    """Split autograd.grad output into one flat fp32 vector per layer; unused params count as zeros."""
    out, i = [], 0
    for ps in layers:
        gs = grads[i : i + len(ps)]
        i += len(ps)
        out.append(
            torch.cat(
                [(g if g is not None else torch.zeros_like(p)).float().flatten() for g, p in zip(gs, ps, strict=True)]
            )
        )
    return out
