"""The VLM side of the policy: SmolVLM2's text layers run as our own loop, exposing per-layer K/V.

Only the first `n_layers` layers are kept (01a §3: 16 of 32). The expert reads each layer's K/V,
so the last kept layer needs only its K/V projections; its attention output and MLP are skipped.
"""

from __future__ import annotations

from typing import cast

import torch.nn.functional as F
from jaxtyping import Bool, Float, Int
from torch import Tensor, nn
from transformers import LlamaConfig, LlamaModel
from transformers.models.llama.modeling_llama import LlamaDecoderLayer, apply_rotary_pos_emb

KV = tuple[Float[Tensor, "b kv_heads p head_dim"], Float[Tensor, "b kv_heads p head_dim"]]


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
        return cls(lm.embed_tokens, nn.ModuleList(lm.layers[:n_layers]), lm.rotary_emb, lm.config)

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
        last = len(self.layers) - 1
        for i, layer in enumerate(cast(list[LlamaDecoderLayer], self.layers)):
            attn = layer.self_attn
            x = layer.input_layernorm(h)
            q, k, v = (self._heads(p(x)) for p in (attn.q_proj, attn.k_proj, attn.v_proj))
            q, k = apply_rotary_pos_emb(q, k, cos, sin)
            kv.append((k, v))
            if i == last:
                break
            o = F.scaled_dot_product_attention(
                q, k, v, attn_mask=attn_mask[:, None], scale=attn.scaling, enable_gqa=True
            )
            h = h + attn.o_proj(o.transpose(1, 2).flatten(2))
            h = h + layer.mlp(layer.post_attention_layernorm(h))
        return kv

    def _heads(self, x: Tensor) -> Tensor:
        return x.unflatten(-1, (-1, self.head_dim)).transpose(1, 2)


def route_kv(kv: list[KV], mode: str) -> list[KV]:
    """The only stop-gradient on the VLM -> expert path (01 §7.1). mode: "frozen" or "coupled".

    expert_first runs call this with the mode for the current step (frozen before the switch).
    """
    if mode == "frozen":
        return [(k.detach(), v.detach()) for k, v in kv]
    if mode == "coupled":
        return kv
    raise ValueError(f"kv mode must be 'frozen' or 'coupled', got {mode!r}")
