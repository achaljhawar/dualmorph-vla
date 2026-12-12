"""Frame -> model-input collation shared by the training and held-out sets (one code path, so both
see identical normalization, padding, view masks and instruction phrasing)."""

from __future__ import annotations

import hashlib
from collections.abc import Sequence

import numpy as np
import torch

from dualmorph.config import EMBODIMENTS, H_MAX
from dualmorph.data.chunks import make_chunk
from dualmorph.data.episodes import Episode
from dualmorph.data.features import FeatureCache
from dualmorph.data.normalize import NormStats, encode

V_MAX = max(e.n_views for e in EMBODIMENTS.values())  # view slots per sample; unused slots are masked


def phrasing(ep: Episode, t: int) -> str:
    """Seed-free and condition-free: a hash of (task, episode, frame) picks one of the seen phrasings."""
    h = int(hashlib.sha256(f"{ep.task}/{ep.episode_id}/{t}".encode()).hexdigest(), 16)
    return ep.instructions[h % len(ep.instructions)]


def frame_batch(
    embodiment: str,
    frames: Sequence[tuple[Episode, int]],
    state_stats: NormStats,
    action_stats: NormStats,
    features: FeatureCache | None = None,
    *,
    compact_views: bool = False,
) -> dict:
    state, actions, time_mask, instruction = [], [], [], []
    for ep, t in frames:
        chunk, mask = make_chunk(ep.actions, t, embodiment)
        # normalize first, then zero the padding (steps past this embodiment's horizon): encode(0) is not 0
        actions.append(np.where(mask[:, None], encode(chunk, action_stats), 0.0))
        state.append(encode(ep.state[t], state_stats))
        time_mask.append(mask)
        instruction.append(phrasing(ep, t))
    n = len(frames)
    n_views = EMBODIMENTS[embodiment].n_views
    v_slots = n_views if compact_views else V_MAX
    out = {
        "state": np.stack(state).astype(np.float32),
        "actions": np.stack(actions).astype(np.float32).reshape(n, H_MAX, -1),
        "time_mask": np.stack(time_mask),
        "instruction": instruction,
        "view_mask": np.tile(np.arange(v_slots) < n_views, (n, 1)),
    }
    if features is not None:
        out["features"] = torch.zeros((n, v_slots, 64, 960), dtype=torch.bfloat16)
        for row, (ep, t) in enumerate(frames):
            f = features.get(ep.task, ep.episode_id, t)
            out["features"][row, : len(f)] = f
    return out
