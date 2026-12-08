"""Stored-frame decoding (Day-0 finding): every decoded frame is RGB, whatever the stored format."""

import io

import cv2
import numpy as np
from PIL import Image

from dualmorph.data.images import decode_frame

RED, BLUE = (255, 0, 0), (0, 0, 255)


def red_over_blue() -> np.ndarray:
    img = np.zeros((32, 32, 3), np.uint8)
    img[:16], img[16:] = RED, BLUE
    return img


def test_legacy_robotwin_jpeg_decodes_to_rgb():
    _, buf = cv2.imencode(".jpg", red_over_blue())  # how RoboTwin wrote it: RGB array, cv2 assumes BGR
    out = decode_frame(buf.tobytes(), "aloha")
    np.testing.assert_allclose(out[8, 8], RED, atol=8)
    np.testing.assert_allclose(out[24, 24], BLUE, atol=8)


def jpeg(img: np.ndarray, **kw) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(img).save(buf, format="JPEG", quality=95, **kw)
    return buf.getvalue()


def test_marked_standard_robotwin_jpeg_is_not_swapped():
    out = decode_frame(jpeg(red_over_blue(), comment=b"XPL-RGB1"), "aloha")
    np.testing.assert_allclose(out[8, 8], RED, atol=8)
    np.testing.assert_allclose(out[24, 24], BLUE, atol=8)


def test_libero_frame_decodes_as_plain_rgb():
    out = decode_frame(jpeg(red_over_blue()), "franka")
    np.testing.assert_allclose(out[8, 8], RED, atol=8)
    np.testing.assert_allclose(out[24, 24], BLUE, atol=8)
