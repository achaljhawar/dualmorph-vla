"""Vision-feature cache (dualmorph.data.features): frozen-encoder outputs per frame and view, keyed by config."""

import io

import numpy as np
import pytest
import torch
from PIL import Image

from dualmorph.data.features import FeatureCache, build_cache
from tests.test_episodes import _libero_dataset


def _png(value: int) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(np.full((8, 8, 3), value, np.uint8)).save(buf, format="PNG")
    return buf.getvalue()


def _solid(cam: str, e: int, t: int) -> bytes:
    return _png(10 * e + t if cam == "a" else 200)  # agentview encodes (episode, frame); wrist is constant


def _mean_encoder(images: np.ndarray) -> np.ndarray:
    """Toy frozen encoder: (B, H, W, 3) uint8 -> (B, 64, 960) tokens all equal to the image's mean pixel."""
    return np.broadcast_to(images.reshape(len(images), -1).mean(1)[:, None, None], (len(images), 64, 960)).copy()


def test_cache_returns_the_encoders_output_for_that_frame_and_view(tmp_path):
    _libero_dataset(
        tmp_path / "data", episodes=[("open the drawer", 2), ("put the bowl on the plate", 3)], img_bytes=_solid
    )
    build_cache("franka", tmp_path / "data", tmp_path / "cache", _mean_encoder, key="k1")

    f = FeatureCache(tmp_path / "cache", "franka", key="k1").get("put the bowl on the plate", "1", 2)

    assert f.shape == (2, 64, 960)  # native views: agentview, wrist
    assert (f[0].float() == 12.0).all() and (f[1].float() == 200.0).all()  # episode 1, frame 2


def test_cache_built_under_another_key_is_refused(tmp_path):
    _libero_dataset(tmp_path / "data", img_bytes=_solid)
    build_cache("franka", tmp_path / "data", tmp_path / "cache", _mean_encoder, key="smolvlm2@rev1")

    with pytest.raises(ValueError, match="stale"):
        FeatureCache(tmp_path / "cache", "franka", key="smolvlm2@rev2")


def test_batch_carries_cached_features_padded_to_three_view_slots(tmp_path):
    from dualmorph.data.loaders import TrainingSet

    _libero_dataset(tmp_path / "data", episodes=[("open the drawer", 5)] * 4, img_bytes=_solid)
    build_cache("franka", tmp_path / "data", tmp_path / "cache", _mean_encoder, key="k")
    ts = TrainingSet("franka", tmp_path / "data")
    task, ep, t = ts.frame_of(3)

    b = ts.batch(np.array([3]), features=FeatureCache(tmp_path / "cache", "franka", key="k"))

    assert b["features"].shape == (1, 3, 64, 960) and b["features"].dtype == torch.bfloat16
    assert (b["features"][0, 0].float() == 10 * int(ep) + t).all()  # agentview of that very frame
    assert (b["features"][0, 2] == 0).all()  # Franka has no third view; view_mask marks it
