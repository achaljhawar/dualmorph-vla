"""Released LeRobot checkpoints behind our Policy protocol, for harness parity (01 §7.4).

Mirrors lerobot-eval's per-step pipeline exactly (lerobot/scripts/lerobot_eval.py rollout):
prepare_canonical_observation -> task -> env preprocessor -> policy preprocessor (with the
checkpoint's camera rename) -> select_action -> postprocessor -> env postprocessor.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
from lerobot.envs.configs import LiberoEnvConfig
from lerobot.envs.factory import make_env_pre_post_processors
from lerobot.envs.utils import prepare_canonical_observation
from lerobot.policies.factory import make_pre_post_processors
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

from dualmorph.config import EMBODIMENTS
from dualmorph.eval.policy import Obs

# Day 0: lerobot/smolvla_libero names its cameras camera1/camera2; LeRobot's LIBERO env says image/image2.
SMOLVLA_LIBERO_RENAME = {
    "observation.images.image": "observation.images.camera1",
    "observation.images.image2": "observation.images.camera2",
}


class LeRobotSmolVLA:
    def __init__(self, repo: str = "lerobot/smolvla_libero", device: str = "cuda") -> None:
        self.policy = SmolVLAPolicy.from_pretrained(repo).to(device)
        self.policy.eval()
        self.policy.config.device = device
        self.pre, self.post = make_pre_post_processors(
            policy_cfg=self.policy.config,
            pretrained_path=repo,
            preprocessor_overrides={
                "device_processor": {"device": device},
                "rename_observations_processor": {"rename_map": SMOLVLA_LIBERO_RENAME},
            },
        )
        self.env_pre, self.env_post = make_env_pre_post_processors(
            env_cfg=LiberoEnvConfig(), policy_cfg=self.policy.config
        )

    def reset(self, seed: int) -> None:
        self.policy.reset()
        # SmolVLA draws its flow noise from torch's global RNG; seeding per episode makes re-evaluation exact.
        torch.manual_seed(seed)  # nosemgrep: no-global-torch-seed (third-party policy, global RNG only)

    @torch.inference_mode()
    def act(self, obs: Obs) -> np.ndarray:
        raw = {k: img[None] for k, img in zip(EMBODIMENTS["franka"].camera_keys, obs.images, strict=True)}
        raw["observation.state"] = obs.state[None].astype(np.float32)
        batch: dict[str, Any] = dict(prepare_canonical_observation(raw))
        batch["task"] = [obs.instruction]
        batch = self.pre(self.env_pre(batch))
        action = self.post(self.policy.select_action(batch))
        action = self.env_post({"action": action})["action"]
        return action.to("cpu").numpy().reshape(1, -1)
