"""Stratified, seed-paired batches (01 §7.5, invariant #13 data-order half)."""

from itertools import islice

import numpy as np

from dualmorph.data.sampler import paired_batches

FRAMES = {"franka": 1000, "aloha": 700}


def test_every_unified_step_has_exactly_32_plus_32():
    for step in islice(paired_batches(FRAMES, seed=0), 100):
        assert {e: len(i) for e, i in step.items()} == {"franka": 32, "aloha": 32}


def test_each_epoch_visits_every_frame_exactly_once():
    n, batch = 96, 32  # 3 steps per epoch
    seen = np.concatenate([s["franka"] for s in islice(paired_batches({"franka": n}, seed=0, batch=batch), 6)])
    for epoch in (seen[:n], seen[n:]):
        np.testing.assert_array_equal(np.sort(epoch), np.arange(n))
    assert not np.array_equal(seen[:n], seen[n:])  # reshuffled each epoch


def test_unified_franka_order_equals_specialist_order_for_same_seed():
    unified = [s["franka"] for s in islice(paired_batches(FRAMES, seed=3), 50)]
    specialist = [s["franka"] for s in islice(paired_batches({"franka": FRAMES["franka"]}, seed=3), 50)]
    np.testing.assert_array_equal(np.concatenate(unified), np.concatenate(specialist))


def test_orders_differ_across_seeds_and_embodiments():
    a = next(paired_batches({"franka": 1000, "aloha": 1000}, seed=0))
    b = next(paired_batches({"franka": 1000}, seed=1))
    assert not np.array_equal(a["franka"], a["aloha"])
    assert not np.array_equal(a["franka"], b["franka"])


def test_diagnostic_order_is_a_separate_stream():
    # 01 §7.6: H4 probes draw from their own iterator, so the training order never depends on them.
    train = list(islice(paired_batches(FRAMES, seed=0), 5))
    diag = list(islice(paired_batches(FRAMES, seed=0, stream="diag"), 5))
    for e in FRAMES:
        assert not np.array_equal(np.concatenate([t[e] for t in train]), np.concatenate([d[e] for d in diag]))
    assert {e: len(i) for e, i in diag[0].items()} == {"franka": 32, "aloha": 32}
