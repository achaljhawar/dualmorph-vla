"""Decode stored dataset frames to RGB uint8 (H, W, 3).

RoboTwin frames are "legacy" JPEGs: an RGB array handed to cv2.imencode, which assumes BGR, so a
standards-conforming decoder (PIL) returns them with red and blue swapped (Day-0 finding).
"""

from __future__ import annotations

import io

import numpy as np
from PIL import Image

from dualmorph.config import EMBODIMENTS

# RoboTwin/XPolicyLab stamp conforming RGB JPEGs with this JPEG COM segment (data/decode_image_bit.py).
RGB_MARKER = b"XPL-RGB1"


def _open(raw: bytes) -> Image.Image:
    return Image.open(io.BytesIO(raw))


def decode_frame(raw: bytes, embodiment: str) -> np.ndarray:
    codec = EMBODIMENTS[embodiment].image_codec
    if codec == "standard":
        return np.asarray(_open(raw).convert("RGB"))
    if codec == "robotwin_bitstream":
        im = _open(raw)
        rgb = np.asarray(im.convert("RGB"))
        if im.info.get("comment") == RGB_MARKER:
            return rgb
        return np.ascontiguousarray(rgb[..., ::-1])  # legacy: channel-reversed bytes
    raise ValueError(f"unknown image codec {codec!r}")
