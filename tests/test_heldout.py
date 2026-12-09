"""HeldOutSet: held-out frames for the open-loop metric and the render-gap check (01a §5-§6).
It sees Split.heldout only, normalizes with the checkpoint's training stats (never refits), keys
each frame as "<task>/<episode>/<t>" for the per-frame noise draws, and can stop each episode early
(the Spark replay of an episode ends at its success)."""

import numpy as np
import pytest

from dualmorph.data.episodes import list_episodes
from dualmorph.data.normalize import QuantileStats
from dualmorph.data.splits import split_episodes
from tests.test_batch import _ramp_tasks

STATS = QuantileStats(q01=np.zeros(14), q99=np.full(14, 100.0))  # encode(x) = x / 50 - 1


def _heldout(root, **kw):
    from dualmorph.data.heldout import HeldOutSet

    return HeldOutSet("aloha", root, state_stats=STATS, action_stats=STATS, **kw)


def test_heldout_set_yields_only_heldout_frames_keyed_by_frame(tmp_path):
    _ramp_tasks(tmp_path)
    (held,) = split_episodes(list_episodes("aloha", tmp_path)).heldout["click_bell"]
    hs = _heldout(tmp_path)
    t_len = int(held.removeprefix("episode")) + 4 - 1  # episode k has k + 4 frames; the last has no action
    assert hs.keys == [f"click_bell/{held}/{t}" for t in range(t_len)]


def test_heldout_batch_uses_the_given_training_stats(tmp_path):
    _ramp_tasks(tmp_path)
    hs = _heldout(tmp_path)
    b = hs.batch(np.array([0]))
    # frame 0: state = qpos(0) = 10, action(0) = qpos(1) = 11; encode with the given stats, not refitted
    assert b["state"][0] == pytest.approx(np.full(14, 10 / 50 - 1))
    assert b["actions"][0, 0] == pytest.approx(np.full(14, 11 / 50 - 1))


def test_heldout_episodes_can_be_cut_to_their_replayed_frames(tmp_path):
    _ramp_tasks(tmp_path)
    (held,) = split_episodes(list_episodes("aloha", tmp_path)).heldout["click_bell"]
    hs = _heldout(tmp_path, frames={f"click_bell/{held}": 2})
    assert hs.keys == [f"click_bell/{held}/0", f"click_bell/{held}/1"]
    assert _heldout(tmp_path, frames={}).keys == []  # an episode missing from frames is skipped
