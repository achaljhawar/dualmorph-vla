"""Batch collation (TrainingSet.batch): native dims, normalized, time and view masks."""

import numpy as np

from dualmorph.config import EMBODIMENTS, H_MAX
from dualmorph.data.loaders import TrainingSet
from tests.test_episodes import _robotwin_episode


def _ramp_tasks(root, n=20):
    """Episode k has T = k + 4 frames; qpos rises 10, 11, 12, ... so a raw 0 is far outside the data range."""
    for k in range(n):
        _robotwin_episode(root, "click_bell", k, 10.0 + np.tile(np.arange(k + 4.0)[:, None], (1, 14)))


def test_end_of_episode_holds_still_and_horizon_padding_is_zero_after_normalization(tmp_path):
    _ramp_tasks(tmp_path)
    ts = TrainingSet("aloha", tmp_path)
    last = max(range(len(ts)), key=lambda i: ts.frame_of(i)[2])  # last frame of the longest episode
    h = EMBODIMENTS["aloha"].horizon

    b = ts.batch(np.array([last]))

    assert b["actions"].shape == (1, H_MAX, 14) and b["state"].shape == (1, 14)
    assert b["time_mask"][0].tolist() == [True] * h + [False] * (H_MAX - h)
    np.testing.assert_array_equal(b["actions"][0, 1:h], np.repeat(b["actions"][0, :1], h - 1, 0))  # held still
    assert not b["actions"][0, h:].any()  # padding past the horizon stays 0, not encode(0)
    assert b["actions"][0, 0, 0] > 1.0  # the largest training action, more than 1 std out: nothing clips it


def test_view_mask_marks_the_cameras_each_embodiment_has(tmp_path):
    from tests.test_episodes import _libero_dataset

    _libero_dataset(tmp_path / "libero", episodes=[("open the drawer", 5)] * 4)
    _ramp_tasks(tmp_path / "robotwin")
    franka, aloha = TrainingSet("franka", tmp_path / "libero"), TrainingSet("aloha", tmp_path / "robotwin")

    assert franka.batch(np.array([0, 1]))["view_mask"].tolist() == [[True, True, False]] * 2  # agentview + wrist
    assert aloha.batch(np.array([0]))["view_mask"].tolist() == [[True, True, True]]  # head + 2 wrists


def test_instruction_is_a_seen_phrasing_varied_across_frames_and_fixed_per_frame(tmp_path):
    phrasings = ("ring the bell", "press the bell", "tap the bell", "hit the bell", "push the bell")
    for k in range(20):
        _robotwin_episode(tmp_path, "click_bell", k, np.zeros((30, 14)), seen=phrasings)
    idx = np.arange(29)  # every frame of the first training episode

    a = TrainingSet("aloha", tmp_path).batch(idx)["instruction"]
    b = TrainingSet("aloha", tmp_path).batch(idx)["instruction"]  # e.g. the specialist's loader

    assert set(a) <= set(phrasings)
    assert len(set(a)) > 1  # RoboTwin's language variety reaches training
    assert a == b  # same frame, same phrasing, in every condition and seed


def test_normalization_stats_never_see_heldout_episodes(tmp_path):
    from dualmorph.data.episodes import list_episodes
    from dualmorph.data.splits import split_episodes

    _ramp_tasks(tmp_path)
    (held,) = split_episodes(list_episodes("aloha", tmp_path)).heldout["click_bell"]
    _robotwin_episode(tmp_path, "click_bell", int(held.removeprefix("episode")), np.full((5, 14), 1e6))

    ts = TrainingSet("aloha", tmp_path)

    assert np.abs(ts.action_stats.mean).max() < 1e3 and np.abs(ts.state_stats.mean).max() < 1e3
