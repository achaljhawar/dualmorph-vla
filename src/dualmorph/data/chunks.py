"""Action chunks matched in seconds: H_e = round(CHUNK_SECONDS x f_e) actions, padded to H_MAX with a
time mask (01a §3 and its 2026-12-12 amendment).

Past the end of a demo the chunk holds the robot still: an absolute target repeats the last one, a
delta action is zero motion with the last gripper command. Those steps are real targets (mask True),
so a chunk near the end looks like any other; only steps past H_e (a shorter-horizon embodiment's
padding up to H_MAX) are masked.
"""

from __future__ import annotations

import numpy as np

from dualmorph.config import EMBODIMENTS, H_MAX


def hold_action(last: np.ndarray, embodiment: str) -> np.ndarray:
    """The action that keeps the robot where the demo left it."""
    kind = EMBODIMENTS[embodiment].action_kind
    if kind == "joint_pos_next":
        return last
    if kind == "eef_delta_pose+gripper":
        held = np.zeros_like(last)
        held[-1] = last[-1]
        return held
    raise NotImplementedError(kind)


def make_chunk(actions: np.ndarray, t: int, embodiment: str) -> tuple[np.ndarray, np.ndarray]:
    """actions: (T, D) aligned so that actions[t] is the action taken at frame t.

    Returns chunk (H_MAX, D) and time_mask (H_MAX,) bool.
    """
    h = EMBODIMENTS[embodiment].horizon
    n = min(h, len(actions) - t)
    chunk = np.zeros((H_MAX, actions.shape[1]), actions.dtype)
    chunk[:n] = actions[t : t + n]
    chunk[n:h] = hold_action(actions[-1], embodiment)
    mask = np.zeros(H_MAX, bool)
    mask[:h] = True
    return chunk, mask
