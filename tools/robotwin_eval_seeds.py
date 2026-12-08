"""Freeze RoboTwin eval seeds on the Spark (01a: expert-filtered once, identical for every condition).

Run from third_party/RoboTwin in the RoboTwin env, after sourcing tools/robotwin_env.sh:
  RT_DENOISER=optix ../../envs/robotwin/bin/python ../../tools/robotwin_eval_seeds.py <task> [n=50]
Admission follows RoboTwin's eval (scripts/eval_policy_xpolicylab.py run_one_batch_episode): seeds from
100000 upward; skip a seed if the scripted expert fails or errors, or if eval setup is unstable. The
instruction is RoboTwin's: a seen description of the expert episode, chosen by random.Random(f"{seed}:select").
Writes reports/robotwin_eval_seeds/<task>.json.
"""

from __future__ import annotations

import json
import random
import sys
import time
from itertools import count
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "day0"))
import robotwin_checks as rc  # noqa: E402  (open3d before sapien; RoboTwin paths; RT_DENOISER)

sys.path.insert(0, str(rc.RT / "description" / "utils"))
from generate_episode_instructions import generate_episode_descriptions  # noqa: E402

ST_SEED = 100000  # RoboTwin: 100000 * (1 + seed), seed = 0
INSTRUCTION_TYPE = "seen"  # env_cfg/task_config/demo_clean.yml: eval_instruction


def main(task: str, n: int) -> None:
    from envs.utils.create_actor import UnStableError  # type: ignore[import-not-found]

    env = getattr(rc.importlib.import_module(f"envs.{task}"), task)()
    args = rc.build_args(task)
    admitted, skipped, t0 = [], [], time.time()
    for seed in count(ST_SEED):
        if len(admitted) == n:
            break
        k = len(admitted)
        try:
            env.setup_demo(now_ep_num=k, seed=seed, is_test=True, **args)
            info = env.play_once()
            ok = bool(env.plan_success and env.check_success())
            env.close_env()
        except UnStableError:
            env.close_env()
            skipped.append({"seed": seed, "reason": "unstable"})
            continue
        except Exception as e:  # noqa: BLE001  RoboTwin skips any expert error
            env.close_env()
            skipped.append({"seed": seed, "reason": f"expert_error:{type(e).__name__}"})
            continue
        if not ok:
            skipped.append({"seed": seed, "reason": "expert_failed"})
            continue
        try:
            env.setup_demo(now_ep_num=k, seed=seed, is_test=True, **args)
            env.close_env()
        except UnStableError:
            env.close_env()
            skipped.append({"seed": seed, "reason": "unstable_eval_setup"})
            continue
        desc = generate_episode_descriptions(task, [info.get("info", {})], n, seed=seed)[0][INSTRUCTION_TYPE]
        instruction = random.Random(f"{seed}:select").choice(desc) if desc else task
        admitted.append({"seed": seed, "instruction": instruction})
        print(json.dumps({"task": task, "k": k, "seed": seed, "s": round(time.time() - t0)}), flush=True)
    out = rc.REPORTS / "robotwin_eval_seeds"
    out.mkdir(exist_ok=True)
    (out / f"{task}.json").write_text(
        json.dumps(
            {"task": task, "instruction_type": INSTRUCTION_TYPE, "admitted": admitted, "skipped": skipped}, indent=1
        )
    )


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 50)
