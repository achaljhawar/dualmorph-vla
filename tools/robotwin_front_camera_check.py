"""Check: does dropping RoboTwin's unused front_camera change what the policy sees, and what does it save?
Same scene, same actions, three episodes: full twice (render determinism), then front_camera dropped.
  ../../envs/robotwin/bin/python ../../tools/robotwin_front_camera_check.py ../../tools <task> <seed> [out.json]
(cwd third_party/RoboTwin, RoboTwin env sourced, RT_DENOISER=optix). Result 2026-12-09, beat_block_hammer
seed 100000: head/left/right byte-identical (MAE 0.0); get_obs 87.0 -> 63.7 ms.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(sys.argv[1]) / "day0"))
import numpy as np  # noqa: E402
import robotwin_checks as rc  # noqa: E402  (open3d before sapien; RoboTwin paths; RT_DENOISER)

CAMS = ("head_camera", "left_camera", "right_camera")


def episode(task: str, seed: int, drop_front: bool, n_obs: int = 6, acts_per_obs: int = 13):
    env = getattr(rc.importlib.import_module(f"envs.{task}"), task)()
    env.setup_demo(now_ep_num=0, seed=seed, is_test=True, **rc.build_args(task))
    if drop_front:
        cams = env.cameras
        keep = [i for i, n in enumerate(cams.static_camera_name) if n != "front_camera"]
        cams.static_camera_list = [cams.static_camera_list[i] for i in keep]
        cams.static_camera_name = [cams.static_camera_name[i] for i in keep]
    q0 = np.asarray(env.get_obs()["joint_action"]["vector"], dtype=np.float64)
    frames, t_obs, names = [], 0.0, []
    for k in range(n_obs):
        for j in range(acts_per_obs):  # a small deterministic wiggle around the start pose
            env.take_action(q0 + 0.01 * np.sin(0.3 * (k * acts_per_obs + j)), action_type="qpos")
        t = time.perf_counter()
        o = env.get_obs()
        t_obs += time.perf_counter() - t
        frames.append({c: np.asarray(o["observation"][c]["rgb"]).copy() for c in CAMS})
        names = list(o["observation"])
    env.close_env()
    return frames, t_obs / n_obs, names


def mae(x: list, y: list) -> dict[str, float]:
    return {
        c: float(np.mean([np.abs(a[c].astype(int) - b[c].astype(int)).mean() for a, b in zip(x, y, strict=True)]))
        for c in CAMS
    }


def identical(x: list, y: list) -> bool:
    return all(np.array_equal(a[c], b[c]) for a, b in zip(x, y, strict=True) for c in CAMS)


def main() -> None:
    task, seed = sys.argv[2], int(sys.argv[3])
    full_a, t_full, names_full = episode(task, seed, drop_front=False)
    full_b, _, _ = episode(task, seed, drop_front=False)
    drop, t_drop, names_drop = episode(task, seed, drop_front=True)
    res = {
        "task": task, "seed": seed, "cams_full": names_full, "cams_drop": names_drop,
        "get_obs_ms_full": round(1000 * t_full, 1), "get_obs_ms_drop": round(1000 * t_drop, 1),
        "full_vs_full_identical": identical(full_a, full_b), "full_vs_full_mae": mae(full_a, full_b),
        "full_vs_drop_identical": identical(full_a, drop), "full_vs_drop_mae": mae(full_a, drop),
    }  # fmt: skip
    print("RESULT " + json.dumps(res))
    if len(sys.argv) > 4:
        Path(sys.argv[4]).write_text(json.dumps(res, indent=2) + "\n")


if __name__ == "__main__":
    main()
