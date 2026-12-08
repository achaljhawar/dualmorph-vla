"""Action chunks matched in seconds (01a §3): H_franka = 16, H_aloha = 13, padded to H_max = 16 with a time mask."""

import numpy as np

from dualmorph.data.chunks import make_chunk


def ramp(T: int, D: int) -> np.ndarray:
    return np.arange(T * D, dtype=np.float32).reshape(T, D)  # row t = [t*D, ..., t*D + D - 1]


def test_franka_chunk_holds_next_16_actions():
    chunk, mask = make_chunk(ramp(40, 7), t=2, embodiment="franka")
    assert chunk.shape == (16, 7) and mask.shape == (16,)
    assert mask.all()
    np.testing.assert_array_equal(chunk[0], [14, 15, 16, 17, 18, 19, 20])  # action at t=2
    np.testing.assert_array_equal(chunk[15], [119, 120, 121, 122, 123, 124, 125])  # action at t=17


def test_aloha_chunk_holds_13_actions_and_masks_the_padding():
    chunk, mask = make_chunk(ramp(40, 14), t=0, embodiment="aloha")
    assert chunk.shape == (16, 14)
    np.testing.assert_array_equal(mask, [True] * 13 + [False] * 3)
    np.testing.assert_array_equal(chunk[12, :2], [168, 169])  # action at t=12
    assert not chunk[13:].any()


def test_chunk_past_episode_end_is_masked():
    chunk, mask = make_chunk(ramp(40, 7), t=35, embodiment="franka")
    np.testing.assert_array_equal(mask, [True] * 5 + [False] * 11)
    np.testing.assert_array_equal(chunk[4, :2], [273, 274])  # last action, t=39
    assert not chunk[5:].any()
