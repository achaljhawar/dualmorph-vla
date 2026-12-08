"""LIBERO evaluator (01 §7.7). Wraps LeRobot's LiberoEnv with the Day-0 fixes and our contracts:

- renders at the training frame size EMBODIMENTS["franka"].image_hw (LeRobot's default 360 cost 6 points);
- observations come in the training orientation (rot180, via LeRobot's canonical_observation);
- the start state is a pure function of (suite, task, init id), so every condition faces the same scenes.
"""

from __future__ import annotations

import os

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("PYOPENGL_PLATFORM", "egl")

import hashlib  # noqa: E402
from dataclasses import dataclass  # noqa: E402
from pathlib import Path  # noqa: E402
from typing import Any  # noqa: E402

import numpy as np  # noqa: E402
from lerobot.sim.integrations.libero import LiberoEnv, canonical_observation  # noqa: E402
from libero.libero import benchmark  # noqa: E402

from dualmorph.config import EMBODIMENTS  # noqa: E402
from dualmorph.eval.policy import Obs, Policy  # noqa: E402


def make_env(suite: str, task_id: int, init_state_id: int, episode_length: int | None = None) -> LiberoEnv:
    h, w = EMBODIMENTS["franka"].image_hw
    return LiberoEnv(
        benchmark.get_benchmark_dict()[suite](),
        task_id,
        suite,
        obs_type="pixels_agent_pos",
        observation_height=h,
        observation_width=w,
        init_states=True,
        episode_index=init_state_id,
        episode_length=episode_length,
    )


def _sim_state(env: LiberoEnv) -> np.ndarray:
    assert env._env is not None
    return np.asarray(env._env.sim.get_state().flatten())


def start_state(suite: str, task_id: int, init_state_id: int) -> np.ndarray:
    """The full MuJoCo state an episode starts from, after LIBERO's settle steps."""
    env = make_env(suite, task_id, init_state_id)
    try:
        env.reset(seed=init_state_id)
        return _sim_state(env)
    finally:
        env.close()


@dataclass(frozen=True)
class Rollout:
    """Everything needed to replay an episode exactly, plus its outcome."""

    suite: str
    task_id: int
    init_state_id: int
    episode_length: int | None
    actions: np.ndarray  # (N, 7) as executed
    success: bool
    final_state_digest: str  # sha256 of the final MuJoCo state

    def save(self, path: Path) -> None:
        arrays: dict[str, Any] = {k: np.asarray(v if v is not None else -1) for k, v in self.__dict__.items()}
        np.savez(path, **arrays)

    @classmethod
    def load(cls, path: Path) -> Rollout:
        d = np.load(path)
        length = int(d["episode_length"])
        return cls(
            str(d["suite"]),
            int(d["task_id"]),
            int(d["init_state_id"]),
            None if length < 0 else length,
            d["actions"],
            bool(d["success"]),
            str(d["final_state_digest"]),
        )


def episode_seed(suite: str, task_id: int, init_state_id: int) -> int:
    """The policy-side seed of one episode: a pure function of the episode, never of the condition."""
    return int(hashlib.sha256(f"{suite}/{task_id}/{init_state_id}".encode()).hexdigest()[:8], 16)


def _obs(raw: dict, instruction: str) -> Obs:
    c = canonical_observation(raw)  # rot180 into the training orientation + 8-D state
    cams = EMBODIMENTS["franka"].camera_keys
    return Obs(tuple(np.asarray(c[k]) for k in cams), np.asarray(c["observation.state"]), instruction)


def _digest(env: LiberoEnv) -> str:
    return hashlib.sha256(_sim_state(env).tobytes()).hexdigest()


def _run(env: LiberoEnv, suite: str, task_id: int, init_state_id: int, length: int | None, next_actions) -> Rollout:
    raw, _ = env.reset(seed=init_state_id)
    executed, success = [], False
    while len(executed) < env._max_episode_steps and not success:
        chunk = next_actions(raw, len(executed))
        if len(chunk) == 0:  # a policy that stops acting, or a replay out of actions
            break
        for a in chunk:
            raw, _, terminated, _, info = env.step(np.asarray(a, dtype=np.float64))
            executed.append(a)
            success = bool(info["is_success"])
            if terminated or len(executed) == env._max_episode_steps:
                break
    return Rollout(suite, task_id, init_state_id, length, np.asarray(executed), success, _digest(env))


def rollout(policy: Policy, suite: str, task_id: int, init_state_id: int, episode_length: int | None = None) -> Rollout:
    env = make_env(suite, task_id, init_state_id, episode_length)
    try:
        policy.reset(episode_seed(suite, task_id, init_state_id))
        return _run(
            env,
            suite,
            task_id,
            init_state_id,
            episode_length,
            lambda raw, _: policy.act(_obs(raw, env.task_description)),
        )
    finally:
        env.close()


def replay(r: Rollout) -> Rollout:
    """Re-execute r.actions open loop from the same start state."""
    env = make_env(r.suite, r.task_id, r.init_state_id, r.episode_length)
    try:
        return _run(env, r.suite, r.task_id, r.init_state_id, r.episode_length, lambda _, t: r.actions[t:])
    finally:
        env.close()
