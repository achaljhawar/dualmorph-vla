"""Day-0: does RoboTwin's scripted expert (cuRobo/MPlib planner) succeed on the Spark for the
seeds that succeeded at data-collection time (x86)? Separates planner/sim breakage from replay drift.

  cd third_party/RoboTwin && ../../envs/robotwin/bin/python ../../tools/day0/robotwin_expert.py <task> [episodes...]
"""

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from robotwin_checks import DATA, REPORTS, build_args, importlib  # noqa: E402


def main(task: str, episodes: list[int]) -> None:
    ep_dir = DATA / task / "aloha-agilex_clean_50"
    seeds = [int(s) for s in (ep_dir / "seed.txt").read_text().split()]
    env = getattr(importlib.import_module(f"envs.{task}"), task)()
    args = build_args(task)
    out = []
    for k in episodes:
        t0 = time.time()
        env.setup_demo(now_ep_num=k, seed=seeds[k], is_test=True, **args)
        env.play_once()
        r = {
            "episode": k,
            "seed": seeds[k],
            "plan_success": bool(env.plan_success),
            "success": bool(env.plan_success and env.check_success()),
            "s": round(time.time() - t0, 1),
        }
        env.close_env()
        out.append(r)
        print(json.dumps(r), flush=True)
    (REPORTS / f"day0_robotwin_expert_{task}.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main(sys.argv[1], [int(x) for x in sys.argv[2:]] or [0, 1])
