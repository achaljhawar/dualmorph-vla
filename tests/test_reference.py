"""01 §7.4 component-level differential tests against LeRobot SmolVLA, and harness parity."""

from pathlib import Path

import numpy as np
import pytest
import torch

from tests._todo import pending, todo

ROOT = Path(__file__).resolve().parents[1]


@todo("Phase 2", "flow-matching loss matches LeRobot SmolVLA on identical tensors")
def test_flow_loss_matches_lerobot():
    pending("flow loss")


@todo("Phase 2", "tau sampler matches LeRobot SmolVLA")
def test_tau_sampler_matches_lerobot():
    pending("tau sampler")


@todo("Phase 2", "Euler sampler matches LeRobot SmolVLA")
def test_euler_sampler_matches_lerobot():
    pending("euler sampler")


@pytest.mark.slow
@pytest.mark.timeout(5400)
def test_harness_parity_smolvla_libero():
    """lerobot/smolvla_libero through OUR evaluator matches lerobot-eval on the same initial states.

    Day 0, lerobot-eval at 256x256, LIBERO-Spatial, init states 0-9 per task: 85/100. Criterion fixed
    before this test first ran (2026-12-09): ours within +-10 points (about 2 SE of the difference).
    """
    if not torch.cuda.is_available():
        pytest.skip("needs a GPU")
    from dualmorph.eval.libero import rollout
    from dualmorph.eval.reference import LeRobotSmolVLA

    policy = LeRobotSmolVLA()
    wins = [[rollout(policy, "libero_spatial", t, init_state_id=i).success for i in range(10)] for t in range(10)]

    per_task = [sum(w) for w in wins]
    print("per task", per_task)
    assert abs(sum(per_task) - 85) <= 10, per_task


def _real_frames() -> list[np.ndarray]:
    """LIBERO agentview + wrist (256x256) and a RoboTwin head frame (240x320, so padding is exercised)."""
    from dualmorph.data.episodes import read_episode
    from dualmorph.data.images import decode_frame

    lib = read_episode("franka", ROOT / "data/libero_hfvla", "?", "0")
    rtw = read_episode("aloha", ROOT / "data/robotwin/extracted", "click_bell", "episode0")
    return [
        decode_frame(lib.frames["observation.images.image"][0], "franka"),
        decode_frame(lib.frames["observation.images.image2"][0], "franka"),
        decode_frame(rtw.frames["head_camera"][0], "aloha"),
    ]


@pytest.mark.slow
@pytest.mark.timeout(900)
def test_frozen_vision_matches_lerobot_smolvla_image_path():
    """Our cached features == LeRobot's SmolVLA image path on the base SmolVLM2 weights.

    Reference: SmolVLAPolicy.prepare_images (preprocessing) -> SmolVLMWithExpertModel.embed_image, with
    LeRobot loading the base VLM itself. Not the weights of lerobot/smolvla_libero: that checkpoint was
    trained with freeze_vision_encoder=false, so its encoder drifted (max weight diff 0.03).
    """
    if not (ROOT / "data/libero_hfvla").is_dir() or not torch.cuda.is_available():
        pytest.skip("needs the datasets and a GPU")
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
    from lerobot.policies.smolvla.smolvlm_with_expert import SmolVLMWithExpertModel

    from dualmorph.models.vision import VLM_ID, FrozenVision

    frames = _real_frames()
    ours = [FrozenVision("cuda").encode(f[None])[0].float() for f in frames]

    policy = SmolVLAPolicy.from_pretrained("lerobot/smolvla_libero")  # its config drives prepare_images
    base = SmolVLMWithExpertModel(model_id=VLM_ID, load_vlm_weights=True).to("cuda")
    base.eval()  # its train() override returns None, so no chaining
    key = next(iter(policy.config.image_features))
    ref = []
    with torch.inference_mode():
        for f in frames:
            x = torch.from_numpy(f).permute(2, 0, 1)[None].float().div(255).to("cuda")
            (img,), _ = policy.prepare_images({key: x})
            ref.append(base.embed_image(img)[0].float())

    for o, r in zip(ours, ref, strict=True):
        assert o.shape == r.shape == (64, 960)
        assert torch.nn.functional.cosine_similarity(o, r, dim=-1).min() > 0.999
