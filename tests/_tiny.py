"""Tiny CPU models and batches for the Phase-2 model tests (fp32, real Llama code, random weights)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
from transformers import LlamaConfig, LlamaModel

from dualmorph.config import EMBODIMENTS, H_MAX, Embodiment, Topology
from dualmorph.models.policy import ExpertSpec, Policy, PrefixInputs
from dualmorph.models.vlm import VLMPrefix
from dualmorph.trainer import StepBatch

D_VLM = 48
IMG_TOKENS = 4  # per view (64 in the real model)
BOTH: tuple[Embodiment, Embodiment] = ("franka", "aloha")


def tiny_text_model(layers: int = 3, seed: int = 0) -> LlamaModel:
    torch.manual_seed(seed)
    cfg = LlamaConfig(
        vocab_size=100,
        hidden_size=D_VLM,
        intermediate_size=64,
        num_hidden_layers=layers,
        num_attention_heads=3,
        num_key_value_heads=1,  # grouped-query attention, as in SmolVLM2 (15 query / 5 KV heads)
        head_dim=16,
        rope_parameters={"rope_type": "default", "rope_theta": 100000.0},
    )
    return LlamaModel(cfg).eval()


def tiny_policy(
    topology: Topology = "unified_sep_expert", embodiments: tuple[Embodiment, ...] = BOTH, seed: int = 0
) -> Policy:
    vlm = VLMPrefix.from_text_model(tiny_text_model(layers=2), n_layers=2)  # same "pretrained" VLM for every seed
    spec = ExpertSpec(width=32, mlp_dim=64, n_prompt=2)
    return Policy(vlm, topology, embodiments, spec, seed=seed)


@dataclass
class TinyBatch:
    prefix: PrefixInputs
    state: torch.Tensor
    actions: torch.Tensor
    time_mask: torch.Tensor
    a0: torch.Tensor
    tau: torch.Tensor

    def step_batch(self) -> StepBatch:
        return StepBatch(prefix=self.prefix, state=self.state, actions=self.actions, time_mask=self.time_mask)

    def loss_kwargs(self) -> dict[str, Any]:
        return dict(
            prefix=self.prefix,
            state=self.state,
            actions=self.actions,
            time_mask=self.time_mask,
            a0=self.a0,
            tau=self.tau,
        )


def tiny_batch(e: Embodiment, b: int = 2, seed: int = 0) -> TinyBatch:
    spec = EMBODIMENTS[e]
    g = torch.Generator().manual_seed(seed)
    view_mask = torch.zeros(b, 3, dtype=torch.bool)
    view_mask[:, : spec.n_views] = True
    features = torch.randn(b, 3, IMG_TOKENS, D_VLM, generator=g) * view_mask[:, :, None, None]
    ids = torch.randint(0, 100, (b, 5), generator=g)
    text_mask = torch.ones(b, 5, dtype=torch.bool)
    text_mask[-1, -2:] = False  # a shorter instruction, right-padded
    time_mask = torch.zeros(b, H_MAX, dtype=torch.bool)
    time_mask[:, : spec.horizon] = True
    actions = torch.randn(b, H_MAX, spec.action_dim, generator=g) * time_mask[:, :, None]
    return TinyBatch(
        prefix=PrefixInputs(features=features, view_mask=view_mask, ids=ids, text_mask=text_mask),
        state=torch.randn(b, spec.state_dim, generator=g),
        actions=actions,
        time_mask=time_mask,
        a0=torch.randn(b, H_MAX, spec.action_dim, generator=g),
        tau=torch.rand(b, generator=g),
    )
