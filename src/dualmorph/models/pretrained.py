"""SmolVLM2 and the policy built on it. Both training and evaluation load them here."""

from __future__ import annotations

from typing import Any

import torch

from dualmorph.config import N_VLM_LAYERS, TrainConfig
from dualmorph.models.policy import ExpertSpec, Policy
from dualmorph.models.vision import VLM_ID, VLM_REVISION
from dualmorph.models.vlm import VLMPrefix


def load_policy(cfg: TrainConfig, device: str | torch.device) -> Policy:
    """SmolVLM2's first N_VLM_LAYERS text layers (fp32 master weights) + fresh experts for cfg."""
    from transformers import AutoModelForImageTextToText

    vlm = AutoModelForImageTextToText.from_pretrained(VLM_ID, revision=VLM_REVISION, dtype=torch.float32)
    prefix = VLMPrefix.from_text_model(vlm.model.text_model, N_VLM_LAYERS)
    return Policy(prefix, cfg.topology, cfg.embodiments, ExpertSpec(), seed=cfg.seed).to(device)


def load_tokenizer() -> Any:
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(VLM_ID, revision=VLM_REVISION)
