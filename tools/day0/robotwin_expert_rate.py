"""Day-0: unconditional scripted-expert success rate on consecutive seeds (compare with the x86
collection rate implied by seed.txt: len(seeds) / (max(seed) + 1))."""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from robotwin_checks import REPORTS, build_args, importlib  # noqa: E402

task, n = sys.argv[1], int(sys.argv[2])
env = getattr(importlib.import_module(f"envs.{task}"), task)()
args = build_args(task)
ok = []
for s in range(n):
    try:
        env.setup_demo(now_ep_num=s, seed=s, is_test=True, **args)
        env.play_once()
        ok.append(bool(env.plan_success and env.check_success()))
    except Exception as e:  # UnStableError etc. count as failures, as in collection
        ok.append(False)
        print("ERR", s, type(e).__name__, flush=True)
    env.close_env()
    print(json.dumps({"seed": s, "success": ok[-1]}), flush=True)
r = {"task": task, "n": n, "successes": sum(ok), "rate": sum(ok) / n, "per_seed": ok}
(REPORTS / f"day0_robotwin_expert_rate_{task}.json").write_text(json.dumps(r, indent=2))
print("RATE", task, r["successes"], "/", n)
