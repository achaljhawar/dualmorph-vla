"""The policy: VLM prefix -> route_kv -> per-embodiment expert -> velocity (01a §3-4).

Topologies (01a §4): "specialist" and "unified_sep_expert" give each embodiment its own trunk;
"unified_shared_expert" shares one trunk. Stems (prompt, state and action projections) are always
per embodiment. The VLM never sees robot state.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass

import torch
from jaxtyping import Bool, Float, Int
from torch import Tensor, nn

from dualmorph.config import EMBODIMENTS, H_MAX, Embodiment, Topology
from dualmorph.models.expert import ExpertTrunk, Stem, init_, init_inputs_, tau_embedding
from dualmorph.models.flow import euler, fm_loss, interpolate
from dualmorph.models.vlm import KV, VLMPrefix, route_kv
from dualmorph.rng import make_stream


@dataclass(frozen=True)
class ExpertSpec:
    width: int = 720
    mlp_dim: int = 2048
    n_prompt: int = 16


@dataclass
class PrefixInputs:
    features: Float[Tensor, "b v n d"]  # cached SigLIP + connector tokens; absent views are masked
    view_mask: Bool[Tensor, "b v"]
    ids: Int[Tensor, "b t"]  # instruction tokens
    text_mask: Bool[Tensor, "b t"]


class Policy(nn.Module):
    def __init__(
        self, vlm: VLMPrefix, topology: Topology, embodiments: tuple[Embodiment, ...], expert: ExpertSpec, seed: int
    ):
        super().__init__()
        if topology == "specialist" and len(embodiments) != 1:
            raise ValueError("a specialist has exactly one embodiment")
        self.vlm = vlm
        self.topology = topology
        self.embodiments = embodiments
        self.spec = expert
        lm_cfg = vlm.config
        trunk_args = dict(
            n_layers=len(vlm.layers),
            width=expert.width,
            n_heads=lm_cfg.num_attention_heads,
            n_kv_heads=lm_cfg.num_key_value_heads,
            head_dim=vlm.head_dim,
            mlp_dim=expert.mlp_dim,
            eps=lm_cfg.rms_norm_eps,
        )
        keys = ("shared",) if topology == "unified_shared_expert" else embodiments
        self.trunks = nn.ModuleDict({k: ExpertTrunk(**trunk_args) for k in keys})  # type: ignore[arg-type]
        self.stems = nn.ModuleDict(
            {
                e: Stem(EMBODIMENTS[e].state_dim, EMBODIMENTS[e].action_dim, expert.width, expert.n_prompt)
                for e in embodiments
            }
        )
        # Seed pairing (01a §5): an embodiment's stem, then its own trunk, draw from "<e>_init" only, so
        # U-sep's Franka expert equals S_F's and U-shared's stems equal the specialists' stems.
        for e in embodiments:
            g = make_stream(seed, f"{e}_init").torch
            init_(self.stems[e], g)
            stem = self.stems[e]
            assert isinstance(stem, Stem)
            init_inputs_(stem, g)
            if e in self.trunks:
                init_(self.trunks[e], g)
        if "shared" in self.trunks:
            init_(self.trunks["shared"], make_stream(seed, "init").torch)

    def groups(self) -> dict[str, list[nn.Parameter]]:
        """Optimizer groups (01 §7.3 #12): every trainable parameter in exactly one group."""
        g = {"vlm": list(self.vlm.parameters())}
        if self.topology == "unified_shared_expert":
            g["expert_shared"] = list(self.trunks["shared"].parameters())
            g |= {f"stems_{e}": list(self.stems[e].parameters()) for e in self.embodiments}
        else:
            g |= {f"expert_{e}": [*self.trunks[e].parameters(), *self.stems[e].parameters()] for e in self.embodiments}
        return g

    @torch.inference_mode()
    def group_hashes(self) -> dict[str, str]:
        """sha256 of each optimizer group's values, logged at step 0 of every run (01 §7.3 #13)."""
        out = {}
        for name, params in self.groups().items():
            h = hashlib.sha256()
            for p in params:
                h.update(p.to(device="cpu", dtype=torch.float32, copy=True).numpy().tobytes())
            out[name] = h.hexdigest()[:16]
        return out

    def prefix_kv(self, p: PrefixInputs) -> tuple[list[KV], Bool[Tensor, "b p"]]:
        b, _, n, d = p.features.shape
        feats = p.features * p.view_mask[:, :, None, None]  # a masked view contributes exact zeros
        # SmolVLA scales image and text embeddings by sqrt(d) and, by default (train_expert_only=True),
        # feeds them to a frozen VLM; we match it, so FZ here is SmolVLA's own recipe (01a §3).
        img = feats.flatten(1, 2) * math.sqrt(d)
        txt = self.vlm.embed_tokens(p.ids) * math.sqrt(d)
        emb = torch.cat([img.to(txt.dtype), txt], dim=1)
        valid = torch.cat([p.view_mask.repeat_interleave(n, dim=1), p.text_mask], dim=1)
        mask = valid[:, None, :].expand(b, valid.shape[1], valid.shape[1])  # bidirectional over valid keys
        pos = (valid.cumsum(1) - 1).clamp(min=0)
        return self.vlm.layers_kv(emb, mask, pos), valid

    def velocity(
        self,
        e: Embodiment,
        kv: list[KV],
        prefix_valid: Bool[Tensor, "b p"],
        state: Float[Tensor, "b ds"],
        a_tau: Float[Tensor, "b h da"],
        tau: Float[Tensor, " b"],
        time_mask: Bool[Tensor, "b h"],
    ) -> Float[Tensor, "b h da"]:
        stem: Stem = self.stems[e]  # type: ignore[assignment]
        trunk = self.trunks["shared" if self.topology == "unified_shared_expert" else e]
        b, h, _ = a_tau.shape
        n_ctx = self.spec.n_prompt + 1
        t = tau_embedding(tau, self.spec.width)[:, None].expand(b, h, -1)
        x = torch.cat(
            [
                stem.prompt.expand(b, -1, -1),
                stem.state_in(state)[:, None],
                stem.action_time(torch.cat([stem.action_in(a_tau), t], dim=-1)),
            ],
            dim=1,
        )
        suffix_valid = torch.cat([time_mask.new_ones(b, n_ctx), time_mask], dim=1)
        keys = torch.cat([prefix_valid, suffix_valid], dim=1)
        mask = keys[:, None, :].expand(b, x.shape[1], keys.shape[1])
        pos = prefix_valid.sum(1, keepdim=True) + suffix_valid.cumsum(1) - 1
        cos, sin = self.vlm.rotary_emb(x, pos)
        return stem.action_out(trunk(x, kv, mask, cos, sin)[:, n_ctx:])

    def loss(
        self,
        e: Embodiment,
        prefix: PrefixInputs,
        state: Tensor,
        actions: Tensor,
        time_mask: Tensor,
        a0: Tensor,
        tau: Tensor,
        kv_mode: str,
    ) -> Float[Tensor, " b"]:
        """Per-sample flow-matching loss. kv_mode is "frozen" or "coupled" (see route_kv)."""
        kv, valid = self.prefix_kv(prefix)
        kv = route_kv(kv, kv_mode)
        a_tau = interpolate(a0, actions, tau)
        v = self.velocity(e, kv, valid, state, a_tau, tau, time_mask)
        return fm_loss(v, a0, actions, time_mask)

    @torch.inference_mode()
    def predict_chunk(
        self, e: Embodiment, prefix: PrefixInputs, state: Tensor, a0: Float[Tensor, "b h_max da"], steps: int = 10
    ) -> Float[Tensor, "b h da"]:
        """Integrate the velocity field from A_0 with one VLM pass: the prefix K/V is computed once."""
        kv, valid = self.prefix_kv(prefix)
        h = EMBODIMENTS[e].horizon
        time_mask = torch.zeros(a0.shape[0], H_MAX, dtype=torch.bool, device=a0.device)
        time_mask[:, :h] = True
        return euler(lambda a, tau: self.velocity(e, kv, valid, state, a, tau, time_mask), a0, steps)[:, :h]
