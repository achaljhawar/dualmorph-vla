"""Pilot prep (01a §7 budget): wall-clock cost of RoboTwin evaluation on the Spark.

Simulator: episode 0 of each task's frozen eval list, driven by a hold-position policy (each chunk
repeats the current qpos), so every episode runs to the task's step limit: the worst case, which is
what a failing policy costs. Policy: the real model's predict_chunk (10 Euler steps, bf16, batch 1)
timed separately. Writes reports/robotwin_eval_timing.json.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

from dualmorph.config import EMBODIMENTS, H_MAX, ROBOTWIN_TASKS, TrainConfig
from dualmorph.eval.robotwin import RoboTwinSim, _run, eval_episodes

ROOT = Path(__file__).resolve().parents[1]
H = EMBODIMENTS["aloha"].exec_horizon  # actions run per policy call (the plan is longer)


def time_policy(n: int = 50) -> float:
    from dualmorph.models.policy import PrefixInputs
    from dualmorph.train import load_policy

    cfg = TrainConfig(name="timing", routing="frozen", topology="specialist", embodiments=("aloha",), seed=0, steps=1)
    pol = load_policy(cfg, "cuda").eval()
    prefix = PrefixInputs(
        features=torch.zeros(1, 3, 64, 960, device="cuda"),
        view_mask=torch.ones(1, 3, dtype=torch.bool, device="cuda"),
        ids=torch.ones(1, 48, dtype=torch.long, device="cuda"),
        text_mask=torch.ones(1, 48, dtype=torch.bool, device="cuda"),
    )
    state, a0 = torch.zeros(1, 14, device="cuda"), torch.zeros(1, H_MAX, 14, device="cuda")
    with torch.autocast("cuda", dtype=torch.bfloat16):
        for _ in range(5):
            pol.predict_chunk("aloha", prefix, state, a0)
        torch.cuda.synchronize()
        t = time.perf_counter()
        for _ in range(n):
            pol.predict_chunk("aloha", prefix, state, a0)
        torch.cuda.synchronize()
    return (time.perf_counter() - t) / n


def main() -> int:
    tasks = sys.argv[1:] or list(ROBOTWIN_TASKS)
    out: dict = {"horizon": H, "tasks": {}}
    with RoboTwinSim() as sim:
        for task in tasks:
            seed, instruction = eval_episodes(task)[0]
            t = time.perf_counter()
            r = _run(sim, task, 0, seed, instruction, lambda m, _: np.repeat(m["state"][None], H, axis=0))
            dt = time.perf_counter() - t
            out["tasks"][task] = {"steps": len(r.actions), "seconds": round(dt, 2), "success": r.success}
            print(task, out["tasks"][task], flush=True)
    out["policy_s_per_chunk"] = time_policy()
    steps = sum(v["steps"] for v in out["tasks"].values())
    secs = sum(v["seconds"] for v in out["tasks"].values())
    chunks = sum(-(-v["steps"] // H) for v in out["tasks"].values())
    per_ep = (secs + chunks * out["policy_s_per_chunk"]) / len(out["tasks"])
    out["summary"] = {
        "sim_s_per_step": secs / steps,
        "worst_case_s_per_episode": per_ep,
        "worst_case_gpu_h_per_checkpoint_16x50": per_ep * 16 * 50 / 3600,
    }
    print(json.dumps(out["summary"], indent=2))
    (ROOT / "reports" / "robotwin_eval_timing.json").write_text(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
