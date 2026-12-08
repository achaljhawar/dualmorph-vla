"""Stratified per-embodiment batches: every step draws exactly `batch` frames from each embodiment.

Each embodiment's frame order comes from its own stream ("<e>_data", dualmorph.rng), so it depends
only on (seed, embodiment): a unified run and the matching specialist see the same order.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping

import numpy as np

from dualmorph.rng import make_stream


def _frame_order(n: int, seed: int, embodiment: str) -> Iterator[int]:
    rng = make_stream(seed, f"{embodiment}_data").np
    while True:  # epochs: a fresh permutation each time, so every frame is visited once per epoch
        yield from rng.permutation(n).tolist()


def paired_batches(n_frames: Mapping[str, int], seed: int, batch: int = 32) -> Iterator[dict[str, np.ndarray]]:
    orders = {e: _frame_order(n, seed, e) for e, n in n_frames.items()}
    while True:
        yield {e: np.fromiter(order, np.int64, count=batch) for e, order in orders.items()}
