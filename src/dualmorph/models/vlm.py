"""The VLM side of the policy: SmolVLM2's text layers run as our own loop, exposing per-layer K/V.

Only the first `n_layers` layers are kept (01a §3: 16 of 32). Q/K/V and Gate/Up linear projections
are horizontally fused (exact linear equivalence, fewer GEMM launches). The last kept layer stores
only its input norm and fused K/V projection (its Q, attention output and MLP are never reached).
"""

from __future__ import annotations

import copy
from typing import cast

import torch
import torch.nn.functional as F
from jaxtyping import Bool, Float, Int
from torch import Tensor, nn
from transformers import LlamaConfig, LlamaModel
from transformers.models.llama.modeling_llama import LlamaDecoderLayer, apply_rotary_pos_emb, rotate_half

KV = tuple[Float[Tensor, "b kv_heads p head_dim"], Float[Tensor, "b kv_heads p head_dim"]]


@torch.inference_mode()
def _cat_weights(projs: tuple[nn.Linear, ...]) -> Tensor:
    return torch.cat([p.weight for p in projs], dim=0)


def _fused_linear(projs: tuple[nn.Linear, ...]) -> nn.Linear:
    w = _cat_weights(projs).clone()  # normal tensor outside inference_mode -> trainable leaf Parameter
    lin = nn.Linear(w.shape[1], w.shape[0], bias=False, dtype=w.dtype, device=w.device)
    lin.weight = nn.Parameter(w)
    return lin


class _FusedVLMLayer(nn.Module):
    """Exact horizontal fusion of a LlamaDecoderLayer (QKV + Gate/Up; KV-only on the last layer)."""

    def __init__(self, layer: LlamaDecoderLayer, *, is_last: bool) -> None:
        super().__init__()
        attn = layer.self_attn
        q_proj = cast(nn.Linear, attn.q_proj)
        k_proj = cast(nn.Linear, attn.k_proj)
        v_proj = cast(nn.Linear, attn.v_proj)
        self.is_last = is_last
        self.q_dim = q_proj.out_features
        self.kv_dim = k_proj.out_features
        self.scaling = float(attn.scaling)
        self.input_layernorm = copy.deepcopy(layer.input_layernorm)
        if is_last:
            self.kv_proj = _fused_linear((k_proj, v_proj))
        else:
            self.qkv_proj = _fused_linear((q_proj, k_proj, v_proj))
            self.o_proj = copy.deepcopy(cast(nn.Linear, attn.o_proj))
            self.post_attention_layernorm = copy.deepcopy(layer.post_attention_layernorm)
            gate_proj = cast(nn.Linear, layer.mlp.gate_proj)
            up_proj = cast(nn.Linear, layer.mlp.up_proj)
            self.gate_up_proj = _fused_linear((gate_proj, up_proj))
            self.down_proj = copy.deepcopy(cast(nn.Linear, layer.mlp.down_proj))


class VLMPrefix(nn.Module):
    def __init__(self, embed_tokens: nn.Embedding, layers: nn.ModuleList, rotary_emb: nn.Module, config: LlamaConfig):
        super().__init__()
        self.embed_tokens = embed_tokens
        self.layers = layers
        self.rotary_emb = rotary_emb
        self.config = config
        self.head_dim: int = config.head_dim or config.hidden_size // config.num_attention_heads

    @classmethod
    def from_text_model(cls, lm: LlamaModel, n_layers: int) -> VLMPrefix:
        if not 0 < n_layers <= len(lm.layers):
            raise ValueError(f"n_layers must be in 1..{len(lm.layers)}")
        fused = nn.ModuleList(
            _FusedVLMLayer(cast(LlamaDecoderLayer, lm.layers[i]), is_last=(i == n_layers - 1)) for i in range(n_layers)
        )
        return cls(copy.deepcopy(lm.embed_tokens), fused, lm.rotary_emb, lm.config)

    def layers_kv(
        self,
        embeds: Float[Tensor, "b p d"],
        attn_mask: Bool[Tensor, "b p p"],
        positions: Int[Tensor, "b p"],
    ) -> list[KV]:
        """Per-layer post-RoPE (K, V). attn_mask[b, i, j] is True where query i may attend to key j."""
        h = embeds
        cos, sin = self.rotary_emb(h, positions)
        kv: list[KV] = []
        for layer in cast(list[_FusedVLMLayer], self.layers):
            x = layer.input_layernorm(h)
            if layer.is_last:
                k_raw, v_raw = layer.kv_proj(x).split((layer.kv_dim, layer.kv_dim), dim=-1)
                k, v = self._heads(k_raw), self._heads(v_raw)
                k = (k * cos.unsqueeze(1)) + (rotate_half(k) * sin.unsqueeze(1))
                kv.append((k, v))
                break
            q_raw, k_raw, v_raw = layer.qkv_proj(x).split((layer.q_dim, layer.kv_dim, layer.kv_dim), dim=-1)
            q, k, v = self._heads(q_raw), self._heads(k_raw), self._heads(v_raw)
            q, k = apply_rotary_pos_emb(q, k, cos, sin)
            kv.append((k, v))
            o = F.scaled_dot_product_attention(
                q, k, v, attn_mask=attn_mask[:, None], scale=layer.scaling, enable_gqa=True
            )
            h = h + layer.o_proj(o.transpose(1, 2).flatten(2))
            g, u = layer.gate_up_proj(layer.post_attention_layernorm(h)).chunk(2, dim=-1)
            h = h + layer.down_proj(F.silu(g) * u)
        return kv

    def _heads(self, x: Tensor) -> Tensor:
        return x.unflatten(-1, (-1, self.head_dim)).transpose(1, 2)


@torch.inference_mode()
def copy_into(prefix: VLMPrefix, lm: LlamaModel) -> None:
    """Put a (fine-tuned) prefix's weights back into the full text model it was cut from. What the prefix
    never had, the rest of its last layer and all later layers, stays pretrained."""

    def split(fused: nn.Linear, projs: tuple[nn.Linear, ...]) -> None:
        for piece, proj in zip(fused.weight.split([p.out_features for p in projs]), projs, strict=True):
            proj.weight.copy_(piece)

    lm.embed_tokens.load_state_dict(prefix.embed_tokens.state_dict())
    kept = cast(list[_FusedVLMLayer], prefix.layers)
    for fused, full in zip(kept, cast(list[LlamaDecoderLayer], lm.layers), strict=False):
        attn, mlp = full.self_attn, full.mlp
        q, k, v = (cast(nn.Linear, x) for x in (attn.q_proj, attn.k_proj, attn.v_proj))
        full.input_layernorm.load_state_dict(fused.input_layernorm.state_dict())
        if fused.is_last:
            split(fused.kv_proj, (k, v))
            return
        split(fused.qkv_proj, (q, k, v))
        split(fused.gate_up_proj, (cast(nn.Linear, mlp.gate_proj), cast(nn.Linear, mlp.up_proj)))
        attn.o_proj.load_state_dict(fused.o_proj.state_dict())
        mlp.down_proj.load_state_dict(fused.down_proj.state_dict())
        full.post_attention_layernorm.load_state_dict(fused.post_attention_layernorm.state_dict())


def route_kv(kv: list[KV], mode: str) -> list[KV]:
    """The only stop-gradient on the VLM -> expert path (01 §7.1). mode: "frozen" or "coupled".

    expert_first runs call this with the mode for the current step (frozen before the switch).
    """
    if mode == "frozen":
        return [(k.detach(), v.detach()) for k, v in kv]
    if mode == "coupled":
        return kv
    raise ValueError(f"kv mode must be 'frozen' or 'coupled', got {mode!r}")
