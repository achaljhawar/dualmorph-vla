"""Day-0 RoboTwin checks: headless render, demo replay -> success, render parity, interface.

Run on the Spark, from the RoboTwin env:
  cd third_party/RoboTwin && ../../envs/robotwin/bin/python ../../tools/day0/robotwin_checks.py <task> [episodes...]
Replays the recorded qpos trajectory of each demo (same scene seed) through the eval
action path (take_action, qpos) and checks the simulator reports success.
"""

from __future__ import annotations

import io
import json
import os
import sys
import time
from pathlib import Path

# isort: split
import open3d  # noqa: F401  must load before sapien (Day-0: sapien-then-open3d segfaults on aarch64)

# isort: split
import h5py
import numpy as np
import yaml
from PIL import Image

RT = Path.cwd()
assert (RT / "envs" / "_base_task.py").exists(), "run from third_party/RoboTwin"
sys.path.insert(0, str(RT))
ROOT = RT.parents[1]
REPORTS = ROOT / "reports"
DATA = ROOT / "data" / "robotwin" / "extracted"

import importlib  # noqa: E402

from envs._GLOBAL_CONFIGS import CONFIGS_PATH  # noqa: E402

# Day 0: SAPIEN's bundled OIDN 2.0.1 CUDA module has SASS for sm_70-90 only (no PTX), so on GB10
# (sm_121) RoboTwin's "oidn" denoiser silently fails and eval frames keep ray-tracing noise.
# RT_DENOISER=optix|none overrides it without patching RoboTwin.
DENOISER = os.environ.get("RT_DENOISER")
# Output-name suffix: denoiser, then RT_TAG (e.g. "replay10") so later runs never overwrite Day-0 reports.
TAG = "".join("_" + x for x in (DENOISER, os.environ.get("RT_TAG")) if x)
if DENOISER:
    import sapien  # noqa: E402

    _set_denoiser = sapien.render.set_ray_tracing_denoiser
    sapien.render.set_ray_tracing_denoiser = lambda _name: _set_denoiser(DENOISER)


def build_args(task: str) -> dict:
    with open(os.path.join(CONFIGS_PATH, "demo_clean.yml"), encoding="utf-8") as f:
        args = yaml.safe_load(f)
    args["task_name"] = task
    with open(os.path.join(CONFIGS_PATH, "_embodiment_config.yml"), encoding="utf-8") as f:
        emb = yaml.safe_load(f)
    robot_file = emb[args["embodiment"][0]]["file_path"]
    with open(os.path.join(robot_file, "config.yml"), encoding="utf-8") as f:
        emb_cfg = yaml.safe_load(f)
    args.update(
        left_robot_file=robot_file,
        right_robot_file=robot_file,
        left_embodiment_config=emb_cfg,
        right_embodiment_config=emb_cfg,
        dual_arm_embodied=True,
        embodiment_name=str(args["embodiment"][0]),
        render_freq=0,
        eval_video_log=False,
        collect_data=False,
        eval_mode=True,
        save_path=str(REPORTS / "robotwin_tmp"),
    )
    return args


def decode_pil(raw) -> np.ndarray:
    """Standards-conforming decode. Wrong for legacy RoboTwin JPEGs (red/blue swapped)."""
    return np.asarray(Image.open(io.BytesIO(bytes(raw))).convert("RGB"))


def decode(raw) -> np.ndarray:
    """RoboTwin's own codec: handles legacy (cv2-on-RGB) and marked standard JPEGs."""
    from data.decode_image_bit import decode_image_bit

    return np.asarray(decode_image_bit(bytes(raw)))


def main(task: str, episodes: list[int]) -> None:
    ep_dir = DATA / task / "aloha-agilex_clean_50"
    seeds = [int(s) for s in (ep_dir / "seed.txt").read_text().split()]
    env = getattr(importlib.import_module(f"envs.{task}"), task)()
    args = build_args(task)
    out = {"task": task, "denoiser": DENOISER or "oidn", "episodes": []}
    for k in episodes:
        with h5py.File(ep_dir / "data" / f"episode{k}.hdf5") as f:
            qpos = f["joint_action/vector"][:]
            raw = {c: bytes(f[f"observation/{c}_camera/rgb"][0]) for c in ("head", "left", "right")}
        data0 = {c: decode(b) for c, b in raw.items()}
        head0 = data0["head"]
        t0 = time.time()
        env.setup_demo(now_ep_num=k, seed=seeds[k], is_test=True, **args)
        t_setup = time.time() - t0
        obs = env.get_obs()
        sim_head = obs["observation"]["head_camera"]["rgb"]
        mae = {
            c: float(np.abs(obs["observation"][f"{c}_camera"]["rgb"].astype(np.float32) - data0[c]).mean())
            for c in data0
        }
        mae["head_pil_decode"] = float(np.abs(sim_head.astype(np.float32) - decode_pil(raw["head"])).mean())
        Image.fromarray(np.concatenate([sim_head, head0], 1)).save(
            REPORTS / f"day0_robotwin_parity_{task}_ep{k}{TAG}.png"
        )
        state0_err = float(np.abs(np.asarray(obs["joint_action"]["vector"]) - qpos[0]).max())
        t1 = time.time()
        for t in range(1, len(qpos)):
            env.take_action(qpos[t], action_type="qpos")
            if env.eval_success:
                break
        t_roll = time.time() - t1
        succ = bool(env.eval_success or env.check_success())
        out["episodes"].append(
            {
                "episode": k,
                "seed": seeds[k],
                "T": len(qpos),
                "steps_run": t,
                "replay_success": succ,
                "state0_max_abs_err": state0_err,
                "render_mae": mae,
                "sim_head_shape": list(sim_head.shape),
                "setup_s": round(t_setup, 2),
                "rollout_s": round(t_roll, 2),
                "s_per_action": round(t_roll / max(t, 1), 4),
            }
        )
        env.close_env()
        print(json.dumps(out["episodes"][-1]), flush=True)
    REPORTS.mkdir(exist_ok=True)
    (REPORTS / f"day0_robotwin_{task}{TAG}.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main(sys.argv[1], [int(x) for x in sys.argv[2:]] or [0, 1, 2])
