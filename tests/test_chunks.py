"""Action chunks matched in seconds (01a §3, amended 2026-12-12): plans of 3 s (H_franka = 60, H_aloha = 50),
padded to H_max = 60 with a time mask; past a demo's end the plan holds the robot still."""

import numpy as np

from dualmorph.config import EMBODIMENTS, H_MAX
from dualmorph.data.chunks import hold_action, make_chunk


def ramp(T: int, D: int) -> np.ndarray:
    return np.arange(T * D, dtype=np.float32).reshape(T, D)  # row t = [t*D, ..., t*D + D - 1]


def test_horizons_plan_3s_and_execute_0_8s():
    f, a = EMBODIMENTS["franka"], EMBODIMENTS["aloha"]
    assert (f.horizon, f.exec_horizon, a.horizon, a.exec_horizon, H_MAX) == (60, 16, 50, 13, 60)


def test_franka_chunk_holds_next_60_actions():
    chunk, mask = make_chunk(ramp(100, 7), t=2, embodiment="franka")
    assert chunk.shape == (60, 7) and mask.all()
    np.testing.assert_array_equal(chunk[0], [14, 15, 16, 17, 18, 19, 20])  # action at t=2
    np.testing.assert_array_equal(chunk[59, :2], [427, 428])  # action at t=61


def test_aloha_chunk_holds_50_actions_and_masks_the_padding_to_h_max():
    chunk, mask = make_chunk(ramp(100, 14), t=0, embodiment="aloha")
    assert chunk.shape == (60, 14)
    np.testing.assert_array_equal(mask, [True] * 50 + [False] * 10)
    np.testing.assert_array_equal(chunk[49, :2], [686, 687])  # action at t=49
    assert not chunk[50:].any()


def test_absolute_targets_past_the_end_repeat_the_last_one():
    acts = ramp(40, 14)
    chunk, mask = make_chunk(acts, t=35, embodiment="aloha")
    np.testing.assert_array_equal(mask, [True] * 50 + [False] * 10)
    np.testing.assert_array_equal(chunk[:5], acts[35:])
    np.testing.assert_array_equal(chunk[5:50], np.repeat(acts[-1:], 45, 0))  # still: the last target, held


def test_delta_actions_past_the_end_are_zero_motion_with_the_last_gripper_command():
    acts = ramp(40, 7)
    chunk, mask = make_chunk(acts, t=38, embodiment="franka")
    assert mask.all()
    np.testing.assert_array_equal(chunk[:2], acts[38:])
    assert not chunk[2:, :6].any()
    np.testing.assert_array_equal(chunk[2:, 6], np.full(58, acts[-1, 6]))
    np.testing.assert_array_equal(
        hold_action(np.array([0.1, 0.2, 0.3, 0, 0, 0, -1.0]), "franka"), [0, 0, 0, 0, 0, 0, -1]
    )
