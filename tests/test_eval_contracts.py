"""01 §7.7 evaluation reproducibility + Day-0 render findings, enforced in the evaluators."""

from pathlib import Path

import numpy as np
import pytest
import torch

from dualmorph.config import EMBODIMENTS

ROOT = Path(__file__).resolve().parents[1]


def _needs_robotwin():
    if not (ROOT / "envs/robotwin/bin/python").exists() or not (ROOT / "data/robotwin/extracted").is_dir():
        pytest.skip("needs the RoboTwin env and data")


@pytest.mark.slow
@pytest.mark.timeout(1200)
def test_wrist_cameras_see_what_the_dataset_saw_mid_episode():
    """Replayed demo actions: wrist frames at every chunk boundary render like the dataset's. Frame 0 alone
    missed SAPIEN 3.0.3's 0.1 m near plane, which only clips once the gripper is close to an object.
    Measured 2026-12-12 on these 3 tasks, median wrist MAE per task: 3.5-4.0 at 0.1 m, 1.0-1.3 at 0.01 m
    (single worst frames are noisy: 20-36 vs 7-19). Threshold 2.5, between the two."""
    from dualmorph.data.episodes import ROBOTWIN_SETTING, read_episode
    from dualmorph.data.images import decode_frame
    from dualmorph.eval.robotwin import RoboTwinSim

    _needs_robotwin()
    data = ROOT / "data/robotwin/extracted"
    median: dict[str, float] = {}
    with RoboTwinSim() as sim:
        for task in ("beat_block_hammer", "place_empty_cup", "move_can_pot"):
            seed = int((data / task / ROBOTWIN_SETTING / "seed.txt").read_text().split()[0])
            ep = read_episode("aloha", data, task, "episode0")
            m, t, maes = sim.reset(task, seed, 0, "x"), 0, []
            while t + 13 <= len(ep.actions) and not m["done"]:
                m = sim.step(ep.actions[t : t + 13])
                t += 13
                for cam in ("left_camera", "right_camera"):
                    ref = decode_frame(ep.frames[cam][t], "aloha").astype(np.float32)
                    maes.append(float(np.abs(m[cam].astype(np.float32) - ref).mean()))
            median[task] = float(np.median(maes))
    assert max(median.values()) < 2.5, median


@pytest.mark.slow
@pytest.mark.timeout(1200)
def test_robotwin_eval_uses_optix_and_passes_render_parity():
    """Frame 0 of our simulator, reset to a recorded demo's seed, renders like the dataset frame (Day 0).

    Statistic fixed before this test was written (2026-12-09): per-camera-group median MAE over 5 tasks
    within RENDER_PARITY_MAE. With SAPIEN's broken OIDN on GB10, Day 0 measured head ~4.4, wrists ~6.7.
    """
    from dualmorph.config import RENDER_PARITY_MAE, ROBOTWIN_TASKS
    from dualmorph.data.episodes import read_episode
    from dualmorph.data.images import decode_frame
    from dualmorph.eval.robotwin import RoboTwinSim

    _needs_robotwin()
    data = ROOT / "data/robotwin/extracted"
    mae: dict[str, list[float]] = {"head": [], "wrist": []}
    with RoboTwinSim() as sim:
        for task in ROBOTWIN_TASKS[:5]:
            seed = int((data / task / "aloha-agilex_clean_50/seed.txt").read_text().split()[0])
            m = sim.reset(task, seed, 0, "parity check")
            ep = read_episode("aloha", data, task, "episode0")
            for cam in EMBODIMENTS["aloha"].camera_keys:
                d = np.abs(m[cam].astype(np.float32) - decode_frame(ep.frames[cam][0], "aloha")).mean()
                mae["head" if cam == "head_camera" else "wrist"].append(float(d))

    for group, values in mae.items():
        assert np.median(values) <= RENDER_PARITY_MAE["aloha"][group], (group, values)


@pytest.mark.slow
@pytest.mark.timeout(1200)
def test_robotwin_start_state_is_identical_across_simulator_processes():
    from dualmorph.eval.robotwin import RoboTwinSim, eval_episodes

    _needs_robotwin()
    seed, instruction = eval_episodes("click_alarmclock")[0]
    starts = []
    for _ in range(2):  # two processes, as two conditions' evaluations
        with RoboTwinSim() as sim:
            starts.append(sim.reset("click_alarmclock", seed, 0, instruction))

    for key in (*EMBODIMENTS["aloha"].camera_keys, "state"):
        np.testing.assert_array_equal(starts[0][key], starts[1][key])


class _Jitter:
    """Holds the current joint targets plus seeded noise: moves the arms without wrecking the scene."""

    def reset(self, seed: int) -> None:
        self.rng = np.random.default_rng(seed)

    def act(self, obs) -> np.ndarray:
        assert len(obs.images) == 3 and obs.state.shape == (14,) and obs.instruction
        return obs.state + self.rng.normal(0, 0.02, size=(13, 14))


@pytest.mark.slow
@pytest.mark.timeout(1200)
def test_robotwin_rollout_saved_and_replayable(tmp_path):
    from dualmorph.eval.robotwin import RoboTwinSim, Rollout, replay, rollout

    _needs_robotwin()
    with RoboTwinSim() as sim:
        r = rollout(_Jitter(), sim, "click_alarmclock", 0)
        r.save(tmp_path / "r.npz")
        again = replay(sim, Rollout.load(tmp_path / "r.npz"))

    assert len(r.actions) > 0
    assert (again.success, again.final_state_digest) == (r.success, r.final_state_digest)


@pytest.mark.slow
@pytest.mark.timeout(2400)
def test_parallel_robotwin_eval_matches_serial():
    """Seam H (01 §7.7): workers change only wall-clock. One policy per worker and per-episode seeding,
    so any worker count gives byte-identical rollouts, returned in the order asked."""
    from dualmorph.eval.robotwin import evaluate

    _needs_robotwin()
    episodes = [("click_alarmclock", 0), ("click_alarmclock", 1), ("click_bell", 0), ("click_bell", 1)]
    serial = evaluate(_Jitter, episodes, workers=1)
    parallel = evaluate(_Jitter, episodes, workers=2)
    assert [(r.task, r.k) for r in parallel] == episodes
    for a, b in zip(serial, parallel, strict=True):
        np.testing.assert_array_equal(a.actions, b.actions)
        assert (a.success, a.final_state_digest) == (b.success, b.final_state_digest)


class _FirstObs:
    def reset(self, seed: int) -> None:
        self.obs = None

    def act(self, obs) -> np.ndarray:
        self.obs = self.obs or obs
        return np.zeros((1, 7))


@pytest.mark.slow
def test_libero_eval_render_matches_training_frames():
    """Day 0: LeRobot renders 360x360 by default (rendering at 256 lifted Spatial 79 -> 85) and the dataset
    stores frames rotated 180 deg. The evaluator must hand the policy frames shaped and oriented like training."""
    from dualmorph.data.episodes import list_episodes, read_episode
    from dualmorph.data.images import decode_frame
    from dualmorph.eval.libero import make_env, rollout

    root = ROOT / "data/libero_hfvla"
    if not root.is_dir():
        pytest.skip("needs the LIBERO dataset")
    task_id = 0
    instruction = make_env("libero_goal", task_id, 0).task_description
    p = _FirstObs()
    rollout(p, "libero_goal", task_id, init_state_id=0, episode_length=1)
    ep = read_episode("franka", root, instruction, list_episodes("franka", root)[instruction][0])

    assert p.obs is not None
    for view, cam in zip(p.obs.images, EMBODIMENTS["franka"].camera_keys, strict=True):
        data = decode_frame(ep.frames[cam][0], "franka").astype(np.float32)
        assert view.shape == data.shape == (256, 256, 3)
        mae = np.abs(view.astype(np.float32) - data).mean()
        mae_flipped = np.abs(np.rot90(view, 2).astype(np.float32) - data).mean()
        assert mae < mae_flipped, (cam, mae, mae_flipped)  # Day 0: 7-9 vs >= 17.7 for agentview


@pytest.mark.slow
def test_identical_initial_states_across_conditions():
    """The start state is a pure function of (suite, task, init id): every checkpoint faces the same scenes."""
    from dualmorph.eval.libero import start_state

    a = start_state("libero_goal", 3, init_state_id=7)
    b = start_state("libero_goal", 3, init_state_id=7)  # a fresh env, as another condition's evaluation
    c = start_state("libero_goal", 3, init_state_id=8)

    np.testing.assert_array_equal(a, b)
    assert not np.array_equal(a, c)


class _RandomPolicy:
    """Seeded random 4-step chunks: enough to move objects, so replay has something to reproduce."""

    def __init__(self, seed: int) -> None:
        self.rng = np.random.default_rng(seed)

    def reset(self, seed: int) -> None:
        pass

    def act(self, obs) -> np.ndarray:
        assert obs.images[0].shape == (256, 256, 3) and obs.state.shape == (8,) and obs.instruction
        return self.rng.uniform(-1, 1, size=(4, 7))


@pytest.mark.slow
def test_rollout_saved_and_replayable(tmp_path):
    from dualmorph.eval.libero import Rollout, replay, rollout

    r = rollout(_RandomPolicy(0), "libero_goal", 0, init_state_id=2, episode_length=40)
    r.save(tmp_path / "r.npz")

    again = replay(Rollout.load(tmp_path / "r.npz"))

    assert len(r.actions) == 40
    assert (again.success, again.final_state_digest) == (r.success, r.final_state_digest)


@pytest.mark.slow
@pytest.mark.timeout(1200)
def test_reeval_same_success_count():
    """Same checkpoint + same episodes -> identical outcomes and identical actions."""

    if not torch.cuda.is_available():
        pytest.skip("needs a GPU")
    from dualmorph.eval.libero import rollout
    from dualmorph.eval.reference import LeRobotSmolVLA

    policy = LeRobotSmolVLA()
    runs = [[rollout(policy, "libero_spatial", 5, init_state_id=i) for i in range(5)] for _ in range(2)]

    assert [r.success for r in runs[0]] == [r.success for r in runs[1]]
    for a, b in zip(*runs, strict=True):
        np.testing.assert_array_equal(a.actions, b.actions)


@pytest.mark.slow
@pytest.mark.timeout(1200)
def test_heldout_episode_rerenders_on_the_spark_frame_for_frame():
    """Seam G (01a §6): replaying a held-out episode's recorded qpos on the Spark yields the frames a
    policy sees at eval time, one per dataset frame, up to the end of the episode or its success."""
    from dualmorph.data.episodes import ROBOTWIN_SETTING, list_episodes, read_episode
    from dualmorph.data.images import decode_frame
    from dualmorph.data.splits import split_episodes
    from dualmorph.eval.render_gap import rerender
    from dualmorph.eval.robotwin import RoboTwinSim

    _needs_robotwin()
    data = ROOT / "data/robotwin/extracted"
    heldout = split_episodes(list_episodes("aloha", data)).heldout
    # Day 0: ~70% of recorded demos replay to success, so 01a §6 keeps only those; use the first one.
    with RoboTwinSim() as sim:
        for task, episode_id in ((t, e) for t in sorted(heldout) for e in heldout[t]):
            seeds = [int(s) for s in (data / task / ROBOTWIN_SETTING / "seed.txt").read_text().split()]
            ep = read_episode("aloha", data, task, episode_id)
            r = rerender(sim, task, episode_id, seeds[int(episode_id.removeprefix("episode"))], ep.actions)
            if r.success:
                break
    assert r.success
    n = len(r.frames)
    assert 1 < n <= len(ep.actions) and r.frames.shape[1:] == (3, 240, 320, 3) and r.frames.dtype == np.uint8
    cams = EMBODIMENTS["aloha"].camera_keys
    data_frames = np.stack([[decode_frame(ep.frames[c][t], "aloha") for c in cams] for t in range(n)])
    aligned = np.abs(r.frames.astype(np.float32) - data_frames).mean()
    shifted = np.abs(r.frames[1:].astype(np.float32) - data_frames[:-1]).mean()
    assert aligned < shifted  # frame t of the replay is dataset frame t, not t +/- 1
