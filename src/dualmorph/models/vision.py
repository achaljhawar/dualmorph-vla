"""The frozen vision path of SmolVLM2-500M: SigLIP + connector -> 64 tokens x 960 per image (01a §3).

Frozen in every condition, so its outputs are cached (dualmorph.data.features). Preprocessing follows
LeRobot SmolVLA exactly: resize_with_pad to 512x512 with zero padding, then pixels in [-1, 1]. The
sqrt(960) embedding scale is applied by the model, not cached.
"""

from __future__ import annotations

import numpy as np
import torch
from lerobot.policies.common.vla_utils import resize_with_pad
from torch import nn

VLM_ID = "HuggingFaceTB/SmolVLM2-500M-Video-Instruct"  # the SmolVLA backbone
VLM_REVISION = "4cde9d208e19519c36917aa170fffc7e381aa0ad"
IMAGE_SIZE = 512


def feature_key() -> str:
    """Everything that changes cached features. A cache built under another key is refused."""
    return f"{VLM_ID}@{VLM_REVISION}|resize_with_pad{IMAGE_SIZE}|pad0|pm1|bf16"


def freeze_(module: nn.Module) -> nn.Module:
    for p in module.parameters():
        p.requires_grad_(False)
    return module.eval()


class FrozenVision(nn.Module):
    def __init__(self, device: str = "cuda", dtype: torch.dtype = torch.bfloat16) -> None:
        super().__init__()
        from transformers import AutoModelForImageTextToText

        vlm = AutoModelForImageTextToText.from_pretrained(VLM_ID, revision=VLM_REVISION, dtype=dtype)
        self.vision = freeze_(vlm.model.vision_model)
        self.connector = freeze_(vlm.model.connector)
        self.device, self.dtype = torch.device(device), dtype
        self.to(self.device)

    @torch.inference_mode()
    def encode(self, images: np.ndarray) -> torch.Tensor:
        """(B, H, W, 3) uint8 RGB -> (B, 64, 960) in self.dtype."""
        x = torch.from_numpy(np.ascontiguousarray(images)).to(self.device).permute(0, 3, 1, 2).float() / 255.0
        x = resize_with_pad(x, IMAGE_SIZE, IMAGE_SIZE, pad_value=0) * 2.0 - 1.0
        h = self.vision(pixel_values=x.to(self.dtype)).last_hidden_state
        return self.connector(h)
