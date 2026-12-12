"""The action expert (01a §3): a transformer that reads the VLM's per-layer K/V (pi0-style joint
attention), plus per-embodiment stems (soft prompt, state encoder, action in/out projections).

Q/K/V and Gate/Up linear projections are horizontally fused while preserving exact slice-wise
deterministic initialisation order (bit-identical initial weights to unfused projections).
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from jaxtyping import Bool, Float
from torch import Tensor, nn
from transformers.models.llama.modeling_llama import apply_rotary_pos_emb

from dualmorph.models.vlm import KV


class SwiGLU(nn.Module):
    def __init__(self, width: int, hidden: int):
        super().__init__()
        self.hidden = hidden
        self.gate_up = nn.Linear(width, 2 * hidden, bias=False)
        self.down = nn.Linear(hidden, width, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        g, u = self.gate_up(x).chunk(2, dim=-1)
        return self.down(F.silu(g) * u)


class ExpertLayer(nn.Module):
    def __init__(self, width: int, n_heads: int, n_kv_heads: int, head_dim: int, mlp_dim: int, eps: float):
        super().__init__()
        self.head_dim = head_dim
        self.q_dim = n_heads * head_dim
        self.kv_dim = n_kv_heads * head_dim
        self.norm_attn = nn.RMSNorm(width, eps=eps)
        self.qkv = nn.Linear(width, self.q_dim + 2 * self.kv_dim, bias=False)
        self.o = nn.Linear(self.q_dim, width, bias=False)
        self.norm_mlp = nn.RMSNorm(width, eps=eps)
        self.mlp = SwiGLU(width, mlp_dim)

    def forward(
        self, h: Float[Tensor, "b s w"], vlm_kv: KV, mask: Bool[Tensor, "b s k"], cos: Tensor, sin: Tensor
    ) -> Float[Tensor, "b s w"]:
        x = self.norm_attn(h)
        q_raw, k_raw, v_raw = self.qkv(x).split((self.q_dim, self.kv_dim, self.kv_dim), dim=-1)
        q, k, v = (t.unflatten(-1, (-1, self.head_dim)).transpose(1, 2) for t in (q_raw, k_raw, v_raw))
        q, k = apply_rotary_pos_emb(q, k, cos, sin)
        k = torch.cat([vlm_kv[0], k], dim=2)
        v = torch.cat([vlm_kv[1], v], dim=2)
        o = F.scaled_dot_product_attention(q, k, v, attn_mask=mask[:, None], scale=self.head_dim**-0.5, enable_gqa=True)
        h = h + self.o(o.transpose(1, 2).flatten(2))
        return h + self.mlp(self.norm_mlp(h))


class ExpertTrunk(nn.Module):
    def __init__(
        self, n_layers: int, width: int, n_heads: int, n_kv_heads: int, head_dim: int, mlp_dim: int, eps: float
    ):
        super().__init__()
        self.layers = nn.ModuleList(
            ExpertLayer(width, n_heads, n_kv_heads, head_dim, mlp_dim, eps) for _ in range(n_layers)
        )
        self.norm = nn.RMSNorm(width, eps=eps)

    def forward(self, h: Tensor, kv: list[KV], mask: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
        for layer, layer_kv in zip(self.layers, kv, strict=True):
            h = layer(h, layer_kv, mask, cos, sin)
        return self.norm(h)


def tau_embedding(tau: Float[Tensor, " b"], width: int, min_period: float = 4e-3, max_period: float = 4.0) -> Tensor:
    """Sinusoidal flow-time embedding (SmolVLA's periods), shape (b, width)."""
    frac = torch.linspace(0.0, 1.0, width // 2, dtype=torch.float64, device=tau.device)
    period = min_period * (max_period / min_period) ** frac
    angle = (2 * math.pi / period)[None] * tau.to(torch.float64)[:, None]
    return torch.cat([torch.sin(angle), torch.cos(angle)], dim=1).to(tau.dtype)


class Stem(nn.Module):
    """Everything embodiment-specific on the expert side, in native dimensions."""

    def __init__(self, state_dim: int, action_dim: int, width: int, n_prompt: int):
        super().__init__()
        self.prompt = nn.Parameter(torch.zeros(n_prompt, width))
        self.state_in = nn.Linear(state_dim, width)
        self.action_in = nn.Linear(action_dim, width)
        self.action_time = nn.Sequential(nn.Linear(2 * width, width), nn.SiLU(), nn.Linear(width, width))
        self.action_out = nn.Linear(width, action_dim)


def init_(module: nn.Module, g: torch.Generator, std: float = 0.02) -> None:
    """Deterministic init from an explicit generator: matrices (and soft prompts) ~ truncated
    N(0, std^2), norm weights 1, biases 0. Never touches the global RNG (01 §7.3 #13)."""
    splits: dict[int, tuple[int, ...]] = {}
    for m in module.modules():
        if isinstance(m, ExpertLayer):
            splits[id(m.qkv.weight)] = (m.q_dim, m.kv_dim, m.kv_dim)
        elif isinstance(m, SwiGLU):
            splits[id(m.gate_up.weight)] = (m.hidden, m.hidden)
    for name, p in module.named_parameters():
        if id(p) in splits:
            for chunk in p.split(splits[id(p)], dim=0):
                nn.init.trunc_normal_(chunk, std=std, a=-2 * std, b=2 * std, generator=g)
        elif p.dim() >= 2:
            nn.init.trunc_normal_(p, std=std, a=-2 * std, b=2 * std, generator=g)
        elif "norm" in name:
            nn.init.ones_(p)
        else:
            nn.init.zeros_(p)


# SmolVLA's state_proj and action_in_proj are nn.Linear(32, width) on inputs padded to 32: PyTorch's
# default init, U(-1/sqrt(32), 1/sqrt(32)) for weights and biases. Our std-0.02 init made the joint
# positions and noisy actions enter ~5x weaker, and training never caught up (state_in rms 0.018 ->
# 0.021 in 10k steps); a 3-task ALOHA model then followed only 39% of a nudge to its joints (01a
# amendment, 2026-12-12).
INPUT_INIT_FAN_IN = 32


def init_inputs_(stem: Stem, g: torch.Generator) -> None:
    """Re-draw the state and action input projections (weights and biases) at SmolVLA's scale."""
    bound = 1 / math.sqrt(INPUT_INIT_FAN_IN)
    for lin in (stem.state_in, stem.action_in):
        for p in (lin.weight, lin.bias):
            nn.init.uniform_(p, -bound, bound, generator=g)
