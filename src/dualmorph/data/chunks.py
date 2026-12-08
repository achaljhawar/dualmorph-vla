"""Action chunks matched in seconds: H_e = round(0.8 s x f_e), padded to H_MAX with a time mask."""

from __future__ import annotations

import numpy as np

from dualmorph.config import EMBODIMENTS, H_MAX


def make_chunk(actions: np.ndarray, t: int, embodiment: str) -> tuple[np.ndarray, np.ndarray]:
    """actions: (T, D) aligned so that actions[t] is the action taken at frame t.

    Returns chunk (H_MAX, D) and time_mask (H_MAX,) bool.
    """
    n = min(EMBODIMENTS[embodiment].horizon, len(actions) - t)  # chunks past the episode end are cut
    chunk = np.zeros((H_MAX, actions.shape[1]), actions.dtype)
    chunk[:n] = actions[t : t + n]
    mask = np.zeros(H_MAX, bool)
    mask[:n] = True
    return chunk, mask
