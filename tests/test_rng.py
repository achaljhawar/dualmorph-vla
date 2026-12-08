"""Seed pairing at the RNG level: an embodiment's stream depends only on (seed, embodiment)."""

import torch

from dualmorph.rng import make_stream, make_streams, sample_flow_noise


def draws(stream, n=3):
    return [sample_flow_noise(stream, 4, 16, 7) for _ in range(n)]


def same(xs, ys):
    return all(torch.equal(a0, b0) and torch.equal(t0, t1) for (a0, t0), (b0, t1) in zip(xs, ys, strict=True))


def test_unified_franka_stream_equals_specialist_regardless_of_aloha():
    unified = make_streams(0, ("franka", "aloha"))
    specialist = make_streams(0, ("franka",))
    sample_flow_noise(unified["aloha"], 32, 13, 14)  # interleaved ALOHA draws must not matter
    u = draws(unified["franka"])
    sample_flow_noise(unified["aloha"], 32, 13, 14)
    assert same(u, draws(specialist["franka"]))


def test_streams_differ_across_embodiments_and_seeds():
    assert not same(draws(make_stream(0, "franka")), draws(make_stream(0, "aloha")))
    assert not same(draws(make_stream(0, "franka")), draws(make_stream(1, "franka")))


def test_diag_stream_is_independent():
    a, b = make_streams(0, ("franka", "diag")), make_streams(0, ("franka",))
    sample_flow_noise(a["diag"], 8, 16, 7)
    assert same(draws(a["franka"]), draws(b["franka"]))


def test_tau_in_unit_interval_and_shapes():
    a0, tau = sample_flow_noise(make_stream(3, "aloha"), 64, 13, 14)
    assert a0.shape == (64, 13, 14) and tau.shape == (64,)
    assert bool(((tau > 0) & (tau < 1)).all())
