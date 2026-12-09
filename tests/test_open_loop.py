"""Seam F (01a §5 secondary metric, §6 render-gap check): open-loop error of the ODE-integrated chunk
on held-out frames over K fixed noise draws. The render-gap penalty compares the same frames rendered
two ways, so a frame's K draws must depend on the frame alone, never on its batch or position."""

import pytest
import torch

from dualmorph.config import EMBODIMENTS
from dualmorph.eval.open_loop import open_loop_errors
from dualmorph.trainer import StepBatch
from tests._tiny import tiny_batch, tiny_policy

KEYS = [
    "beat_block_hammer/episode3/0",
    "beat_block_hammer/episode3/1",
    "click_bell/episode9/40",
    "click_bell/episode9/41",
]


def _rows(b: StepBatch, i: list[int]) -> StepBatch:
    p = b.prefix
    prefix = type(p)(p.features[i], p.view_mask[i], p.ids[i], p.text_mask[i])
    return StepBatch(prefix, b.state[i], b.actions[i], b.time_mask[i])


def test_open_loop_errors_have_one_row_per_draw_and_differ_across_draws():
    pol, b = tiny_policy(), tiny_batch("aloha", b=4, seed=7).step_batch()
    err = open_loop_errors(pol, "aloha", b, KEYS, k=8, seed=0)
    assert err.shape == (8, 4)
    assert torch.all(err > 0) and len({round(v, 6) for v in err[:, 0].tolist()}) == 8


def test_a_frames_draws_do_not_depend_on_its_batch():
    pol, b = tiny_policy(), tiny_batch("aloha", b=4, seed=7).step_batch()
    full = open_loop_errors(pol, "aloha", b, KEYS, k=3, seed=0)
    order = [2, 0, 3]
    part = open_loop_errors(pol, "aloha", _rows(b, order), [KEYS[i] for i in order], k=3, seed=0)
    torch.testing.assert_close(part, full[:, order], rtol=1e-5, atol=1e-7)
    assert not torch.allclose(open_loop_errors(pol, "aloha", b, KEYS, k=3, seed=1), full)  # the seed matters


def test_padded_action_steps_do_not_count():
    pol, b = tiny_policy(), tiny_batch("franka", b=4, seed=7).step_batch()
    h = EMBODIMENTS["franka"].horizon
    time_mask = b.time_mask.clone()
    time_mask[1, h - 3 :] = False  # frame 1 is near its episode end: 3 steps of its chunk are padding
    masked = StepBatch(b.prefix, b.state, b.actions, time_mask)
    junk = b.actions.clone()
    junk[1, h - 3 :] += 100.0
    a = open_loop_errors(pol, "franka", masked, KEYS, k=2, seed=0)
    c = open_loop_errors(pol, "franka", StepBatch(b.prefix, b.state, junk, time_mask), KEYS, k=2, seed=0)
    torch.testing.assert_close(a, c)


def test_frame_keys_must_match_the_batch():
    pol, b = tiny_policy(), tiny_batch("aloha", b=4, seed=7).step_batch()
    with pytest.raises(ValueError, match="frame_keys"):
        open_loop_errors(pol, "aloha", b, KEYS[:3], k=2, seed=0)


def test_render_gap_penalty_is_zero_for_identical_frames_and_signed_by_the_spark_side():
    from dualmorph.eval.render_gap import render_gap_penalty

    pol, b = tiny_policy(), tiny_batch("aloha", b=4, seed=7).step_batch()
    assert render_gap_penalty(pol, "aloha", b, b, KEYS, k=3) == 0.0
    p = b.prefix
    shifted = StepBatch(type(p)(p.features + 0.5, p.view_mask, p.ids, p.text_mask), b.state, b.actions, b.time_mask)
    want = (
        open_loop_errors(pol, "aloha", shifted, KEYS, k=3).mean() - open_loop_errors(pol, "aloha", b, KEYS, k=3).mean()
    ).item()
    assert render_gap_penalty(pol, "aloha", b, shifted, KEYS, k=3) == pytest.approx(want)
