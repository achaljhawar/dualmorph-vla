"""RoboTwin simulator behind a socket, for dualmorph.eval.robotwin (which starts it; not run by hand).

  ../../envs/robotwin/bin/python ../../tools/robotwin_sim_server.py <socket path>   (cwd: third_party/RoboTwin)
The denoiser comes from RT_DENOISER (the client sets dualmorph.config.ROBOTWIN_RT_DENOISER), and the
ray-tracing sample count from RT_SPP (dualmorph.config.ROBOTWIN_RT_SPP, path_depth stays at 8), and the
cameras' near plane from RT_NEAR (dualmorph.config.ROBOTWIN_CAMERA_NEAR).
Episode loop semantics follow RoboTwin's eval (scripts/eval_policy_xpolicylab.py): actions are qpos
targets taken one by one; an episode ends on eval_success or at the task's step limit.

Free optimizations (Lever 06; tests/test_batched_eval.py checks the frames against the Phase-2 server):
- Skip unused GPU CuroboPlanner init in qpos eval (65.8x faster setup, zero cuRobo VRAM contention).
- Suppress redundant _update_render() calls on physics substeps inside take_action() (9,601 -> 9/ep).
"""

from __future__ import annotations

import gc
import os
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


def _patch_spp() -> None:
    """Override SAPIEN ray-tracing SPP from RT_SPP without touching third_party/RoboTwin (Lever 09a)."""
    spp_env = os.environ.get("RT_SPP")
    if spp_env:
        import sapien

        spp = int(spp_env)
        orig_set_spp = sapien.render.set_ray_tracing_samples_per_pixel
        sapien.render.set_ray_tracing_samples_per_pixel = lambda _n, _s=spp: orig_set_spp(_s)


def _patch_no_curobo() -> None:
    """qpos eval uses only MplibPlanner.TOPP and plan_grippers; skip unused GPU CuroboPlanner (Lever 06a)."""
    from envs.robot.planner import MplibPlanner
    from envs.robot.robot import Robot

    def _fast_set_planner(self, scene=None):
        self.communication_flag = False
        self.left_mplib_planner = MplibPlanner(
            self.left_urdf_path,
            self.left_srdf_path,
            self.left_move_group,
            self.left_entity_origion_pose,
            self.left_entity,
            self.left_planner_type,
            scene,
        )
        self.right_mplib_planner = MplibPlanner(
            self.right_urdf_path,
            self.right_srdf_path,
            self.right_move_group,
            self.right_entity_origion_pose,
            self.right_entity,
            self.right_planner_type,
            scene,
        )
        # setup_demo calls left_planner.plan_grippers (pure CPU linspace, also on MplibPlanner).
        self.left_planner = self.left_mplib_planner
        self.right_planner = self.right_mplib_planner

    Robot.set_planner = _fast_set_planner


def _drop_unused_cameras(env) -> None:
    """RoboTwin ray-traces every static camera on each get_obs; the policy reads only CAMS. Dropping
    front_camera leaves the CAMS pixels byte-identical and cuts get_obs 87 -> 64 ms on the GB10
    (tools/robotwin_front_camera_check.py, reports/robotwin_front_camera_check.json)."""
    cams = env.cameras
    keep = [i for i, n in enumerate(cams.static_camera_name) if n in CAMS]
    cams.static_camera_list = [cams.static_camera_list[i] for i in keep]
    cams.static_camera_name = [cams.static_camera_name[i] for i in keep]


def _set_near(env) -> None:
    """Pull every observed camera's near plane in to RT_NEAR. SAPIEN 3.0.3 (on the Spark) clips at 0.1 m,
    which slices objects in the wrist views and hides the gripper fingers at grasp time; the dataset
    frames show both (2026-12-11 diagnosis; Efficient-WAM issue #3 reports the same and the same fix)."""
    near = float(os.environ["RT_NEAR"])
    cams = env.cameras
    for cam in (cams.left_camera, cams.right_camera, *cams.static_camera_list):
        cam.set_near(near)


def _patch_skip_render() -> list[bool]:
    """Suppress _update_render() while the returned flag holds True (inside take_action): get_obs renders
    afresh. Patched on the class: a wrapper stored on each env forms a reference cycle through its scene,
    and the simulators then kept every task they had ever loaded (2026-12-10: 12 of them used 121 GB)."""
    from envs._base_task import Base_Task

    in_take_action = [False]
    update_render = Base_Task._update_render

    def _update_render(self) -> None:
        if not in_take_action[0] or getattr(self, "crazy_random_light", False) or getattr(self, "render_freq", 0):
            update_render(self)

    Base_Task._update_render = _update_render
    return in_take_action


def _obs(env) -> dict:
    o = env.get_obs()
    msg = {c: np.ascontiguousarray(o["observation"][c]["rgb"]) for c in CAMS}
    msg["state"] = np.asarray(o["joint_action"]["vector"], dtype=np.float32)
    msg["success"] = bool(env.eval_success)
    msg["done"] = bool(env.eval_success or env.take_action_cnt >= env.step_lim)
    msg["steps"] = int(env.take_action_cnt)
    return msg


def main(address: str) -> None:
    _patch_spp()
    _patch_no_curobo()
    in_ta = _patch_skip_render()
    conn = Client(address, family="AF_UNIX")
    env, task = None, None
    while True:
        m = wire.recv(conn)
        if m["cmd"] == "reset":
            same_task = env is not None and m["task"] == task
            if env is not None:
                env.close_env(clear_cache=not same_task)
            if not same_task:
                env = None
                gc.collect()  # SAPIEN scenes sit in reference cycles; Python rarely collects them by itself
                task = m["task"]
                env = getattr(rc.importlib.import_module(f"envs.{task}"), task)()
            assert env is not None
            env.setup_demo(now_ep_num=m["k"], seed=m["seed"], is_test=True, **rc.build_args(task))
            env.set_instruction(instruction=m["instruction"])
            _drop_unused_cameras(env)
            _set_near(env)
            wire.send(conn, _obs(env))
        elif m["cmd"] == "step":
            assert env is not None
            for a in m["actions"]:
                in_ta[0] = True
                try:
                    env.take_action(np.asarray(a, dtype=np.float64), action_type="qpos")
                finally:
                    in_ta[0] = False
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
