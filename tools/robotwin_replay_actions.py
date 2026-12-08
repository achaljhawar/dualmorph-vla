"""Replay converted action arrays through RoboTwin's eval action path; print one JSON line per episode.

Run from third_party/RoboTwin in the RoboTwin env, after sourcing tools/robotwin_env.sh:
  ../../envs/robotwin/bin/python ../../tools/robotwin_replay_actions.py actions.npz
actions.npz maps "<task>/<episode_id>" -> (T, 14) actions, actions[t] taken at frame t
(dualmorph.data.episodes alignment). The scene comes from the episode's seed in seed.txt.
"""

from __future__ import annotations

import importlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "day0"))
import numpy as np  # noqa: E402
import robotwin_checks as rc  # noqa: E402  (imports open3d before sapien, sets up RoboTwin paths)


def replay(task: str, episode_id: str, actions: np.ndarray) -> bool:
    k = int(episode_id.removeprefix("episode"))
    seeds = [int(s) for s in (rc.DATA / task / "aloha-agilex_clean_50" / "seed.txt").read_text().split()]
    env = getattr(importlib.import_module(f"envs.{task}"), task)()
    env.setup_demo(now_ep_num=k, seed=seeds[k], is_test=True, **rc.build_args(task))
    for a in actions:
        env.take_action(np.asarray(a, dtype=np.float64), action_type="qpos")
        if env.eval_success:
            break
    ok = bool(env.eval_success or env.check_success())
    env.close_env()
    return ok


if __name__ == "__main__":
    for key, actions in np.load(sys.argv[1]).items():
        task, episode_id = key.split("/")
        print(
            json.dumps({"task": task, "episode": episode_id, "success": replay(task, episode_id, actions)}), flush=True
        )
