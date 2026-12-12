"""Render-gap interaction check (01a §6, pre-registered 2026-12-09).

Held-out RoboTwin episodes are replayed on the Spark from their recorded qpos, so each dataset frame
gets a Spark-rendered twin: the frames a policy sees at eval time. The render-gap penalty of a
checkpoint (dualmorph.eval.checkpoint) is its open-loop error on the Spark twins minus its error on the
dataset frames, with the same K noise draws per frame (openloop_noise is keyed by frame, not by batch).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from dualmorph.config import EMBODIMENTS, ROBOTWIN_CAMERA_NEAR, ROBOTWIN_RT_DENOISER, ROBOTWIN_RT_SPP
from dualmorph.eval.robotwin import RoboTwinSim
from dualmorph.models.vision import feature_key


@dataclass(frozen=True)
class Rerender:
    task: str
    episode_id: str
    frames: np.ndarray  # (n, V, H, W, 3) uint8, EMBODIMENTS["aloha"].camera_keys order; frame t = dataset frame t
    success: bool


def rerender(sim: RoboTwinSim, task: str, episode_id: str, seed: int, actions: np.ndarray) -> Rerender:
    """Reset to the episode's scene and take its recorded actions one by one, keeping the observation
    before each action. Stops when the episode ends (success or step limit): later dataset frames are
    never seen by a policy at eval time."""
    cams = EMBODIMENTS["aloha"].camera_keys
    m = sim.reset(task, seed, int(episode_id.removeprefix("episode")), "render-gap check")
    frames = [np.stack([m[c] for c in cams])]
    for t in range(len(actions)):
        if m["done"]:
            break
        m = sim.step(actions[t : t + 1])
        if t + 1 < len(actions) and not m["done"]:
            frames.append(np.stack([m[c] for c in cams]))
    return Rerender(task, episode_id, np.stack(frames), bool(m["success"]))


def spark_feature_key() -> str:
    """Key of the Spark render cache: feature_key() plus the renderer settings, so a cache rendered at
    another sample count or camera near plane is refused."""
    return f"{feature_key()}|robotwin-{ROBOTWIN_RT_DENOISER}-{ROBOTWIN_RT_SPP}spp-near{ROBOTWIN_CAMERA_NEAR}"
