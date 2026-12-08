"""01 §7.5 data contracts. The matched-design contract is checkable from configs today."""

from pathlib import Path

import pytest

from dualmorph.config import TrainConfig, assert_matched_design
from tests._todo import pending, todo

CONFIGS = Path(__file__).resolve().parents[1] / "configs"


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


@todo("Phase 1", "stratified sampler")
def test_stratified_sampler_exact_32_32():
    pending("every unified step has exactly 32 franka + 32 aloha")


@todo("Phase 1", "held-out split")
def test_heldout_disjoint_and_shared():
    pending("5% episodes/task held out; same list in every condition; disjoint by hash")


@todo("Phase 1", "RoboTwin frames decoded with the bitstream codec")
def test_robotwin_decode_is_rgb():
    pending("loader decodes via decode_image_bit; frame 0 matches the sim render in RGB, not BGR")


@todo("Phase 1", "feature cache parity")
def test_feature_cache_matches_live():
    pending("cached SigLIP features == live encoding on 20 random frames within tolerance")


@pytest.mark.slow
@todo("Phase 1", "RoboTwin conversion replay")
def test_robotwin_conversion_replay():
    pending("replaying converted actions reproduces recorded success on 10 episodes")
