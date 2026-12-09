"""01 §7.4 component-level differential tests against LeRobot SmolVLA, and harness parity."""

from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]


# LeRobot SmolVLA puts noise at t = 1 (NOISE_AT_ONE); we put it at tau = 0. So tau = 1 - t and our
# velocity (A_1 - A_0) is the negative of LeRobot's (noise - actions).


def test_flow_loss_matches_lerobot():
    import torch.nn.functional as F
    from lerobot.policies.common.flow_matching import FlowConvention, make_flow_matching_inputs

    from dualmorph.models.flow import fm_loss, interpolate

    g = torch.Generator().manual_seed(0)
    actions, noise, v_lerobot = (torch.randn(8, 16, 14, generator=g) for _ in range(3))
    t = torch.rand(8, generator=g)
    x_t, u_t, _ = make_flow_matching_inputs(actions, noise, t, convention=FlowConvention.NOISE_AT_ONE)

    torch.testing.assert_close(interpolate(noise, actions, 1 - t), x_t)
    want = F.mse_loss(u_t, v_lerobot, reduction="none").mean(dim=(1, 2))
    full = torch.ones(8, 16, dtype=torch.bool)
    torch.testing.assert_close(fm_loss(-v_lerobot, noise, actions, full), want)


def test_tau_sampler_matches_lerobot():
    # Same distribution as SmolVLA's t ~ 0.999 * Beta(1.5, 1) + 0.001 after mapping tau = 1 - t:
    # both weight the noisy end of the path more (pi0, Sec. 3).
    from lerobot.policies.common.flow_matching import sample_time_beta

    from dualmorph.rng import make_stream, sample_flow_noise

    n = 200_000
    torch.manual_seed(0)  # LeRobot draws from the global RNG
    t = sample_time_beta(n, "cpu", alpha=1.5, beta=1.0, scale=0.999, offset=0.001).double()
    _, tau = sample_flow_noise(make_stream(0, "franka"), n, 1, 1)
    ours, ref = torch.sort(tau.double()).values, torch.sort(1 - t).values
    assert float((ours - ref).abs().max()) < 0.01  # quantile functions agree (n = 200k)
    assert float(tau.min()) >= 0.0 and float(tau.max()) <= 0.999


def test_euler_sampler_matches_lerobot():
    from lerobot.policies.common.flow_matching import FlowConvention, euler_integrate

    from dualmorph.models.flow import euler

    g = torch.Generator().manual_seed(0)
    noise, w = torch.randn(4, 16, 14, generator=g), torch.randn(14, 14, generator=g)

    def v_lerobot(x, t):  # a nonlinear, time-dependent field, so the time grid matters
        return torch.tanh(x @ w) * t[:, None, None] + 0.3 * x

    want = euler_integrate(v_lerobot, noise, 10, convention=FlowConvention.NOISE_AT_ONE)
    got = euler(lambda a, tau: -v_lerobot(a, 1 - tau), noise, steps=10)
    torch.testing.assert_close(got, want)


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
