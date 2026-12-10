"""RoboTwin simulator behind a socket, for dualmorph.eval.robotwin (which starts it; not run by hand).

  ../../envs/robotwin/bin/python ../../tools/robotwin_sim_server.py <socket path>   (cwd: third_party/RoboTwin)
The denoiser comes from RT_DENOISER (the client sets dualmorph.config.ROBOTWIN_RT_DENOISER), and the
ray-tracing sample count from RT_SPP (dualmorph.config.ROBOTWIN_RT_SPP, path_depth stays at 8).
Episode loop semantics follow RoboTwin's eval (scripts/eval_policy_xpolicylab.py): actions are qpos
targets taken one by one; an episode ends on eval_success or at the task's step limit.

Gold Standard free optimizations (Lever 06, 100% byte-identical pixels & qpos):
- Skip unused GPU CuroboPlanner init in qpos eval (65.8x faster setup, zero cuRobo VRAM contention).
- Suppress redundant _update_render() calls on physics substeps inside take_action() (9,601 -> 9/ep).
- Deduplicate Robot._entity_qf passive-force calls (8x -> 1x per scene.step()).
- Replace transforms3d.quaternions.mat2quat (np.linalg.eigh) with exact closed-form Shepperd formula.
- Reuse env.now_obs when take_action() already captured the terminal frame on eval_success.
"""

from __future__ import annotations

import math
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


def _fast_mat2quat(mat: np.ndarray) -> np.ndarray:
    """Exact closed-form Shepperd rotation-matrix -> unit quaternion (w >= 0), avoiding np.linalg.eigh."""
    m00, m01, m02 = float(mat[0, 0]), float(mat[0, 1]), float(mat[0, 2])
    m10, m11, m12 = float(mat[1, 0]), float(mat[1, 1]), float(mat[1, 2])
    m20, m21, m22 = float(mat[2, 0]), float(mat[2, 1]), float(mat[2, 2])
    tr = m00 + m11 + m22
    if tr > 0.0:
        s = math.sqrt(tr + 1.0) * 2.0
        q = np.array([0.25 * s, (m21 - m12) / s, (m02 - m20) / s, (m10 - m01) / s], dtype=np.float64)
    elif m00 > m11 and m00 > m22:
        s = math.sqrt(1.0 + m00 - m11 - m22) * 2.0
        q = np.array([(m21 - m12) / s, 0.25 * s, (m01 + m10) / s, (m02 + m20) / s], dtype=np.float64)
    elif m11 > m22:
        s = math.sqrt(1.0 + m11 - m00 - m22) * 2.0
        q = np.array([(m02 - m20) / s, (m01 + m10) / s, 0.25 * s, (m12 + m21) / s], dtype=np.float64)
    else:
        s = math.sqrt(1.0 + m22 - m00 - m11) * 2.0
        q = np.array([(m10 - m01) / s, (m02 + m20) / s, (m12 + m21) / s, 0.25 * s], dtype=np.float64)
    if q[0] < 0.0:
        q = -q
    return q


def _patch_mat2quat() -> None:
    import transforms3d as t3d
    import transforms3d.quaternions as tq

    tq.mat2quat = _fast_mat2quat
    t3d.quaternions.mat2quat = _fast_mat2quat


def _drop_unused_cameras(env) -> None:
    """RoboTwin ray-traces every static camera on each get_obs; the policy reads only CAMS. Dropping
    front_camera leaves the CAMS pixels byte-identical and cuts get_obs 87 -> 64 ms on the GB10
    (tools/robotwin_front_camera_check.py, reports/robotwin_front_camera_check.json)."""
    cams = env.cameras
    keep = [i for i, n in enumerate(cams.static_camera_name) if n in CAMS]
    cams.static_camera_list = [cams.static_camera_list[i] for i in keep]
    cams.static_camera_name = [cams.static_camera_name[i] for i in keep]


def _install_step_hooks(env) -> tuple[list[bool], set[int]]:
    """Install byte-identical _update_render suppression and _entity_qf dedup on an initialized env."""
    in_ta = [False]
    qf_done: set[int] = set()
    if not getattr(env, "crazy_random_light", False) and not getattr(env, "render_freq", 0):
        orig_upd = env._update_render

        def _wrapped_upd() -> None:
            qf_done.clear()
            if not in_ta[0]:
                orig_upd()

        env._update_render = _wrapped_upd

        def _fast_entity_qf(entity) -> None:
            eid = id(entity)
            if eid in qf_done:
                return
            qf_done.add(eid)
            entity.set_qf(entity.compute_passive_force(gravity=True, coriolis_and_centrifugal=True))

        env.robot._entity_qf = _fast_entity_qf
    return in_ta, qf_done


def _obs(env, *, reuse_success_obs: bool = False) -> dict:
    if reuse_success_obs and env.eval_success and getattr(env, "now_obs", None) is not None:
        o = env.now_obs
    else:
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
    _patch_mat2quat()
    conn = Client(address, family="AF_UNIX")
    env, task = None, None
    in_ta: list[bool] = [False]
    qf_done: set[int] = set()
    while True:
        m = wire.recv(conn)
        if m["cmd"] == "reset":
            same_task = env is not None and m["task"] == task
            if env is not None:
                env.close_env(clear_cache=not same_task)
            if not same_task:
                task = m["task"]
                env = getattr(rc.importlib.import_module(f"envs.{task}"), task)()
            assert env is not None
            env.setup_demo(now_ep_num=m["k"], seed=m["seed"], is_test=True, **rc.build_args(task))
            env.set_instruction(instruction=m["instruction"])
            _drop_unused_cameras(env)
            in_ta, qf_done = _install_step_hooks(env)
            wire.send(conn, _obs(env))
        elif m["cmd"] == "step":
            assert env is not None
            for a in m["actions"]:
                qf_done.clear()
                in_ta[0] = True
                try:
                    env.take_action(np.asarray(a, dtype=np.float64), action_type="qpos")
                finally:
                    in_ta[0] = False
                if env.eval_success or env.take_action_cnt >= env.step_lim:
                    break
            wire.send(conn, _obs(env, reuse_success_obs=True))
        elif m["cmd"] == "close":
            if env is not None:
                env.close_env()
            wire.send(conn, {"ok": True})
            return


if __name__ == "__main__":
    main(sys.argv[1])
