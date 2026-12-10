"""Fused persistent-bf16 / fp32-master Triton AdamW with in-kernel gradient clipping (Lever 02).

Model parameters stay as contiguous bf16 views for compute, while master weights and AdamW moments
(m, v) stay in fp32 so small VLM learning rates (lr_vlm=1e-5) never stall under bf16 ULP rounding.
Per-group moments are allocated lazily on the first step a group receives gradients, preserving the
expert_first contract (01 §7.3 #6: zero VLM optimizer state before switch_step).
"""

import inspect
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import Any

import torch
import triton  # type: ignore[import-untyped]
import triton.language as tl  # type: ignore[import-untyped]
from torch import Tensor, nn


def _adamw_clip_impl(
    p_bf16_ptr,
    g_bf16_ptr,
    m_ptr,
    v_ptr,
    p_fp32_ptr,
    cscale_ptr,
    n_el,
    lr,
    b1,
    b2,
    eps,
    wd,
    bc1,
    bc2,
):
    pid = tl.program_id(0)
    offs = pid * 1024 + tl.arange(0, 1024)
    mask = offs < n_el
    cscale = tl.load(cscale_ptr)
    g = tl.load(g_bf16_ptr + offs, mask=mask, other=0.0).to(tl.float32) * cscale
    p = tl.load(p_fp32_ptr + offs, mask=mask, other=0.0)
    m = tl.load(m_ptr + offs, mask=mask, other=0.0)
    v = tl.load(v_ptr + offs, mask=mask, other=0.0)
    if wd != 0.0:
        p = p * (1.0 - lr * wd)
    m = b1 * m + (1.0 - b1) * g
    v = b2 * v + (1.0 - b2) * g * g
    p = p - lr * (m / bc1) / (tl.sqrt(v / bc2) + eps)
    tl.store(p_fp32_ptr + offs, p, mask=mask)
    tl.store(m_ptr + offs, m, mask=mask)
    tl.store(v_ptr + offs, v, mask=mask)
    tl.store(p_bf16_ptr + offs, p.to(tl.bfloat16), mask=mask)


_adamw_clip_kernel: Any = triton.jit(inspect.unwrap(_adamw_clip_impl))


@dataclass
class _GroupBuf:
    name: str
    params: list[nn.Parameter]
    slices: list[tuple[int, int]]
    p_bf: Tensor
    p_f32: Tensor
    g_bf: Tensor | None = None
    m: Tensor | None = None
    v: Tensor | None = None
    step: int = 0


class FusedBF16MasterAdamW(torch.optim.Optimizer):
    """CUDA-only AdamW holding persistent bf16 param views + fp32 master weights & moments."""

    def __init__(
        self,
        params: Iterable[dict[str, Any]],
        *,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.0,
    ) -> None:
        defaults = {"lr": 1e-4, "betas": betas, "eps": eps, "weight_decay": weight_decay}
        super().__init__(params, defaults)
        self._bufs: dict[str, _GroupBuf] = {}
        self._param_master: dict[int, tuple[str, int, int]] = {}
        for idx, g in enumerate(self.param_groups):
            name = str(g.get("name", f"group_{idx}"))
            ps: list[nn.Parameter] = list(g["params"])
            tot = sum(p.numel() for p in ps)
            dev = ps[0].device
            p_bf = torch.empty(tot, device=dev, dtype=torch.bfloat16)
            p_f32 = torch.empty(tot, device=dev, dtype=torch.float32)
            slices: list[tuple[int, int]] = []
            off = 0
            with torch.no_grad():
                for p in ps:
                    n = p.numel()
                    p_f32[off : off + n].copy_(p.detach().float().view(-1))
                    p_bf[off : off + n].copy_(p_f32[off : off + n].to(torch.bfloat16))
                    p.data = p_bf[off : off + n].view_as(p)
                    slices.append((off, off + n))
                    self._param_master[id(p)] = (name, off, off + n)
                    off += n
            self._bufs[name] = _GroupBuf(name=name, params=ps, slices=slices, p_bf=p_bf, p_f32=p_f32)

    @torch.no_grad()
    def step_with_clip(self, clip_norm: float) -> tuple[dict[str, Tensor], dict[str, Tensor]]:
        """Fused per-group L2 grad clip + AdamW update with zero host sync."""
        self._step_count = getattr(self, "_step_count", 0) + 1
        norms: dict[str, Tensor] = {}
        clips: dict[str, Tensor] = {}
        for idx, g in enumerate(self.param_groups):
            name = str(g.get("name", f"group_{idx}"))
            buf = self._bufs[name]
            has_grad = any(p.grad is not None for p in buf.params)
            if not has_grad:
                zero = buf.p_f32.new_zeros(())
                norms[name] = zero
                clips[name] = zero
                continue
            if buf.g_bf is None:
                n_el = buf.p_f32.numel()
                buf.g_bf = torch.empty(n_el, device=buf.p_f32.device, dtype=torch.bfloat16)
                buf.m = torch.zeros(n_el, device=buf.p_f32.device, dtype=torch.float32)
                buf.v = torch.zeros(n_el, device=buf.p_f32.device, dtype=torch.float32)
            assert buf.g_bf is not None and buf.m is not None and buf.v is not None
            for p, (lo, hi) in zip(buf.params, buf.slices, strict=True):
                if p.grad is not None:
                    buf.g_bf[lo:hi].copy_(p.grad.view(-1))
                else:
                    buf.g_bf[lo:hi].zero_()
            norm = buf.g_bf.float().norm()
            cscale = (clip_norm / (norm + 1e-6)).clamp(max=1.0).to(torch.float32)
            buf.step += 1
            b1, b2 = g["betas"]
            bc1 = 1.0 - b1**buf.step
            bc2 = 1.0 - b2**buf.step
            n_el = buf.p_f32.numel()
            grid = ((n_el + 1023) // 1024,)
            _adamw_clip_kernel[grid](
                buf.p_bf,
                buf.g_bf,
                buf.m,
                buf.v,
                buf.p_f32,
                cscale,
                n_el,
                float(g["lr"]),
                float(b1),
                float(b2),
                float(g["eps"]),
                float(g["weight_decay"]),
                float(bc1),
                float(bc2),
            )
            self.state[buf.params[0]]["step"] = buf.step
            norms[name] = norm
            clips[name] = (norm > clip_norm).float()
        return norms, clips

    def step(self, closure: Callable[[], float] | None = None) -> float | None:  # type: ignore[override]
        loss = closure() if closure is not None else None
        self.step_with_clip(float("inf"))
        return loss

    @torch.no_grad()
    def export_fp32_state_dict(self, policy: nn.Module) -> dict[str, Tensor]:
        """Return policy.state_dict() with managed parameters populated from fp32 master weights."""
        by_name: dict[str, nn.Parameter] = dict(policy.named_parameters())
        sd = policy.state_dict()
        out: dict[str, Tensor] = {}
        for k, v in sd.items():
            p = by_name.get(k)
            if p is not None and id(p) in self._param_master:
                gname, lo, hi = self._param_master[id(p)]
                out[k] = self._bufs[gname].p_f32[lo:hi].view_as(p).clone()
            else:
                out[k] = v.clone()
        return out

    def group_state(self, name: str) -> dict[str, Any]:
        buf = self._bufs[name]
        return {
            "step": buf.step,
            "p_f32": buf.p_f32.detach().cpu(),
            "m": None if buf.m is None else buf.m.detach().cpu(),
            "v": None if buf.v is None else buf.v.detach().cpu(),
        }

    @torch.no_grad()
    def load_group_state(self, name: str, st: dict[str, Any]) -> None:
        buf = self._bufs[name]
        buf.step = int(st["step"])
        buf.p_f32.copy_(st["p_f32"].to(buf.p_f32.device, dtype=torch.float32))
        buf.p_bf.copy_(buf.p_f32.to(torch.bfloat16))
        if st["m"] is not None:
            dev = buf.p_f32.device
            buf.m = st["m"].to(dev, dtype=torch.float32).clone()
            buf.v = st["v"].to(dev, dtype=torch.float32).clone()
            buf.g_bf = torch.empty(buf.p_f32.numel(), device=dev, dtype=torch.bfloat16)
            self.state[buf.params[0]]["step"] = buf.step
        else:
            buf.m = buf.v = buf.g_bf = None
            self.state.pop(buf.params[0], None)

    def state_dict(self) -> dict[str, Any]:
        return {
            "param_groups": [{k: v for k, v in g.items() if k != "params"} for g in self.param_groups],
            "groups": {name: self.group_state(name) for name in self._bufs},
        }

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        for g, saved_g in zip(self.param_groups, state_dict["param_groups"], strict=True):
            for k, v in saved_g.items():
                if k != "params":
                    g[k] = v
        for name, st in state_dict["groups"].items():
            if name in self._bufs:
                self.load_group_state(name, st)
