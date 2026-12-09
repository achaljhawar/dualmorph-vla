"""RoboTwin simulator behind a socket, for dualmorph.eval.robotwin (which starts it; not run by hand).

  ../../envs/robotwin/bin/python ../../tools/robotwin_sim_server.py <socket path>   (cwd: third_party/RoboTwin)
The denoiser comes from RT_DENOISER (the client sets dualmorph.config.ROBOTWIN_RT_DENOISER).
Episode loop semantics follow RoboTwin's eval (scripts/eval_policy_xpolicylab.py): actions are qpos
targets taken one by one; an episode ends on eval_success or at the task's step limit.
"""

from __future__ import annotations

import sys
from multiprocessing.connection import Client
from pathlib import Path

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS / "day0"))
import robotwin_checks as rc  # noqa: E402  (open3d before sapien; RoboTwin paths; RT_DENOISER)

sys.path.insert(0, str(TOOLS.parent / "src" / "dualmorph" / "eval"))
import numpy as np  # noqa: E402
import wire  # noqa: E402

CAMS = ("head_camera", "left_camera", "right_camera")  # == EMBODIMENTS["aloha"].camera_keys


def _drop_unused_cameras(env) -> None:
    """RoboTwin ray-traces every static camera on each get_obs; the policy reads only CAMS. Dropping
    front_camera leaves the CAMS pixels byte-identical and cuts get_obs 87 -> 64 ms on the GB10
    (tools/robotwin_front_camera_check.py, reports/robotwin_front_camera_check.json)."""
    cams = env.cameras
    keep = [i for i, n in enumerate(cams.static_camera_name) if n in CAMS]
    cams.static_camera_list = [cams.static_camera_list[i] for i in keep]
    cams.static_camera_name = [cams.static_camera_name[i] for i in keep]


def _obs(env) -> dict:
    o = env.get_obs()
    msg = {c: np.ascontiguousarray(o["observation"][c]["rgb"]) for c in CAMS}
    msg["state"] = np.asarray(o["joint_action"]["vector"], dtype=np.float32)
    msg["success"] = bool(env.eval_success)
    msg["done"] = bool(env.eval_success or env.take_action_cnt >= env.step_lim)
    msg["steps"] = int(env.take_action_cnt)
    return msg


def main(address: str) -> None:
    conn = Client(address, family="AF_UNIX")
    env, task = None, None
    while True:
        m = wire.recv(conn)
        if m["cmd"] == "reset":
            if env is not None:
                env.close_env()
            if m["task"] != task:
                task = m["task"]
                env = getattr(rc.importlib.import_module(f"envs.{task}"), task)()
            assert env is not None
            env.setup_demo(now_ep_num=m["k"], seed=m["seed"], is_test=True, **rc.build_args(task))
            env.set_instruction(instruction=m["instruction"])
            _drop_unused_cameras(env)
            wire.send(conn, _obs(env))
        elif m["cmd"] == "step":
            assert env is not None
            for a in m["actions"]:
                env.take_action(np.asarray(a, dtype=np.float64), action_type="qpos")
                if env.eval_success or env.take_action_cnt >= env.step_lim:
                    break
            wire.send(conn, _obs(env))
        elif m["cmd"] == "close":
            if env is not None:
                env.close_env()
            wire.send(conn, {"ok": True})
            return


if __name__ == "__main__":
    main(sys.argv[1])
