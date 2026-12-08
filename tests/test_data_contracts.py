"""01 §7.5 data contracts. The matched-design contract is checkable from configs today."""

from pathlib import Path

import h5py
import numpy as np
import pytest
from PIL import Image

from dualmorph.config import RENDER_PARITY_MAE, TrainConfig, assert_matched_design
from dualmorph.data.images import decode_frame
from tests._todo import pending, todo

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = ROOT / "configs"


def test_pilot_configs_are_matched_design():
    u = TrainConfig.from_yaml(CONFIGS / "pilot_cp_usep.yaml")
    for s in ("pilot_sf_cp.yaml", "pilot_sa_cp.yaml"):
        assert_matched_design(u, TrainConfig.from_yaml(CONFIGS / s))


@pytest.mark.parametrize("path", sorted(CONFIGS.glob("*.yaml")), ids=lambda p: p.name)
def test_every_shipped_config_validates(path):
    TrainConfig.from_yaml(path)


@todo("Phase 1", "batch schema")
def test_batch_schema():
    pending("dict keyed by embodiment; dense native dims; view_mask[b,3], time_mask[b,H_max]")


# Stratified 32 + 32 sampler and data-order pairing: tests/test_sampler.py.


@todo("Phase 1", "training loader honours the held-out split")
def test_training_loader_never_yields_heldout_episodes():
    pending("split rules are in tests/test_splits.py; here: the loader excludes Split.heldout and logs the fingerprint")


@pytest.mark.slow
def test_robotwin_decode_matches_sim_render_in_rgb():
    """Real frame 0 vs the Day-0 OptiX sim render of the same seed: RGB fits, the swap does not."""
    ep = ROOT / "data/robotwin/extracted/move_playingcard_away/aloha-agilex_clean_50/data/episode0.hdf5"
    png = ROOT / "reports/day0_robotwin_parity_move_playingcard_away_ep0_optix.png"
    if not (ep.exists() and png.exists()):
        pytest.skip("needs RoboTwin data and the Day-0 parity render")
    with h5py.File(ep) as f:
        ds = f["observation/head_camera/rgb"]
        assert isinstance(ds, h5py.Dataset)
        frame = decode_frame(bytes(ds[0]), "aloha").astype(np.float32)
    sim = np.asarray(Image.open(png).convert("RGB"))[:, : frame.shape[1]].astype(np.float32)
    mae, mae_swapped = np.abs(sim - frame).mean(), np.abs(sim - frame[..., ::-1]).mean()
    assert mae < RENDER_PARITY_MAE["aloha"]["head"] < mae_swapped


@todo("Phase 1", "feature cache parity")
def test_feature_cache_matches_live():
    pending("cached SigLIP features == live encoding on 20 random frames within tolerance")


@pytest.mark.slow
@todo("Phase 1", "RoboTwin conversion replay")
def test_robotwin_conversion_replay():
    pending("replaying converted actions reproduces recorded success on 10 episodes")
