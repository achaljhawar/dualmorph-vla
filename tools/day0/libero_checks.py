"""Day-0 LIBERO checks: control frequency, render orientation, interface constants.

Run on the Spark:  MUJOCO_GL=egl .venv/bin/python tools/day0/libero_checks.py
Writes reports/day0_libero.json and comparison PNGs.
"""

from __future__ import annotations

import io
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("PYOPENGL_PLATFORM", "egl")

from libero.libero import benchmark, get_libero_path  # noqa: E402
from libero.libero.envs import OffScreenRenderEnv  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "libero_hfvla"
REPORTS = ROOT / "reports"
SUITES = ("libero_10", "libero_goal", "libero_spatial", "libero_object")
TRANSFORMS = {
    "identity": lambda x: x,
    "flipud": lambda x: x[::-1],
    "fliplr": lambda x: x[:, ::-1],
    "rot180": lambda x: x[::-1, ::-1],
}


def load_episode(ep: int) -> tuple[pd.DataFrame, str]:
    tasks = pd.read_parquet(DATA / "meta" / "tasks.parquet")
    for f in sorted((DATA / "data").rglob("*.parquet")):
        idx = pd.read_parquet(f, columns=["episode_index"])["episode_index"]
        if (idx == ep).any():
            df = pd.read_parquet(f)
            df = df[df.episode_index == ep].sort_values("frame_index").reset_index(drop=True)
            t = int(df.task_index.iloc[0])
            row = tasks[tasks["task_index"] == t]
            lang = row.index[0] if "task" not in tasks.columns else row["task"].iloc[0]
            return df, str(lang)
    raise KeyError(ep)


def decode(cell) -> np.ndarray:
    raw = cell["bytes"] if isinstance(cell, dict) else cell
    return np.asarray(Image.open(io.BytesIO(raw)).convert("RGB"))


def find_task(lang: str):
    bd = benchmark.get_benchmark_dict()
    for s in SUITES:
        suite = bd[s]()
        for i in range(suite.n_tasks):
            if suite.get_task(i).language.strip().lower() == lang.strip().lower():
                return s, suite, i
    raise KeyError(lang)


def make_env(suite, i: int, res: int = 256):
    task = suite.get_task(i)
    bddl = os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file)
    env = OffScreenRenderEnv(bddl_file_name=bddl, camera_heights=res, camera_widths=res)
    env.seed(0)
    env.reset()
    return env


def sim_gain(env, init_state) -> float:
    """Metres of EEF motion per env step per unit of action, x axis, open loop."""
    env.set_init_state(init_state)
    for _ in range(5):
        env.step(np.zeros(7))
    obs, *_ = env.step(np.zeros(7))
    p0 = obs["robot0_eef_pos"].copy()
    a = np.zeros(7)
    a[0] = 0.5
    n = 20
    for _ in range(n):
        obs, *_ = env.step(a)
    return float((obs["robot0_eef_pos"][0] - p0[0]) / n / a[0])


def data_gain(df: pd.DataFrame) -> float:
    """Least-squares slope of per-frame EEF delta on commanded action, xyz pooled."""
    s = np.stack(df["observation.state"].to_numpy())[:, :3]
    a = np.stack(df["action"].to_numpy())[:-1, :3]
    d = np.diff(s, axis=0)
    a, d = a.ravel(), d.ravel()
    m = np.abs(a) > 0.1
    return float((a[m] @ d[m]) / (a[m] @ a[m]))


def orientation(sim_img: np.ndarray, data_img: np.ndarray) -> dict[str, float]:
    """Mean absolute pixel error per candidate transform; lower is better."""
    s = sim_img.astype(np.float32)
    out = {}
    for name, f in TRANSFORMS.items():
        out[name] = float(np.abs(f(s) - data_img.astype(np.float32)).mean())
        out[name + "_bgr"] = float(np.abs(f(s)[..., ::-1] - data_img.astype(np.float32)).mean())
    return out


def main(episodes: list[int]) -> None:
    info = json.loads((DATA / "meta" / "info.json").read_text())
    report: dict = {
        "dataset_meta_fps": info["fps"],
        "features": {k: v["shape"] for k, v in info["features"].items()},
        "episodes": [],
    }
    for ep in episodes:
        df, lang = load_episode(ep)
        suite_name, suite, ti = find_task(lang)
        env = make_env(suite, ti)
        init = suite.get_task_init_states(ti)[0]
        g_sim = sim_gain(env, init)
        g_data = data_gain(df)
        obs = env.set_init_state(init)
        for _ in range(5):
            obs, *_ = env.step(np.zeros(7))
        sim_agent, sim_wrist = obs["agentview_image"], obs["robot0_eye_in_hand_image"]
        d_agent = decode(df["observation.images.image"].iloc[0])
        d_wrist = decode(df["observation.images.image2"].iloc[0])
        o_agent, o_wrist = orientation(sim_agent, d_agent), orientation(sim_wrist, d_wrist)
        best_a, best_w = min(o_agent, key=o_agent.get), min(o_wrist, key=o_wrist.get)
        trip = np.concatenate([sim_agent, TRANSFORMS[best_a.removesuffix("_bgr")](sim_agent), d_agent], axis=1)
        Image.fromarray(np.ascontiguousarray(trip)).save(REPORTS / f"day0_libero_parity_ep{ep}.png")
        report["episodes"].append(
            {
                "episode": ep,
                "suite": suite_name,
                "task": lang,
                "len": len(df),
                "gain_sim_per_step": g_sim,
                "gain_data_per_frame": g_data,
                "ratio_data_over_sim": g_data / g_sim,
                "agentview": {"best": best_a, **o_agent},
                "wrist": {"best": best_w, **o_wrist},
                "state_dim": len(df["observation.state"].iloc[0]),
                "action_dim": len(df["action"].iloc[0]),
                "action_min": np.stack(df["action"].to_numpy()).min(0).round(3).tolist(),
                "action_max": np.stack(df["action"].to_numpy()).max(0).round(3).tolist(),
                "sim_state_dims": {"eef_pos": 3, "eef_quat": 4, "gripper_qpos": 2},
                "control_freq": env.env.control_freq,
            }
        )
        env.close()
    (REPORTS / "day0_libero.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main([int(x) for x in sys.argv[1:]] or [0])
