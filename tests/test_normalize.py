"""Invariant #11 (01 §7.3, 01a amendment 2026-12-12): per-embodiment (x - mean) / std normalization of the
training split, with nothing clipped."""

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from hypothesis.extra.numpy import arrays

from dualmorph.data.normalize import EPS, MIN_STD, NormStats, decode, encode


def test_training_split_comes_out_zero_mean_unit_std():
    rng = np.random.default_rng(0)
    train = rng.normal(size=(1000, 7)) * [0.5, 0.5, 0.5, 0.1, 0.1, 0.1, 1.0] + 3.0
    y = encode(train, NormStats.fit(train))
    np.testing.assert_allclose(y.mean(0), 0.0, atol=1e-12)
    np.testing.assert_allclose(y.std(0), 1.0, atol=1e-12)


def test_known_values():
    stats = NormStats.fit(np.array([[0.0], [2.0]]))  # mean 1, std 1
    np.testing.assert_allclose(encode(np.array([[3.0], [-1.0]]), stats), [[2.0], [-2.0]])
    np.testing.assert_allclose(decode(np.array([[0.5]]), stats), [[1.5]])


def test_nothing_is_clipped():
    # The old quantile scaling clipped real demo actions (replays: 102/110 raw, 86/110 clipped).
    stats = NormStats.fit(np.linspace(0.0, 1.0, 10001)[:, None])
    far = np.array([[5.0], [-5.0]])
    assert np.abs(encode(far, stats)).max() > 10
    np.testing.assert_allclose(decode(encode(far, stats), stats), far, atol=1e-12)


def test_constant_dimension_encodes_to_zero_and_decodes_back():
    train = np.column_stack([np.linspace(-1, 1, 200), np.full(200, 0.25)])
    stats = NormStats.fit(train)
    y = encode(np.array([[0.0, 0.25]]), stats)
    assert y[0, 1] == 0.0
    assert decode(y, stats)[0, 1] == 0.25


def test_a_barely_varying_dimension_is_refused():
    # Nothing is clipped, so std 1e-4 would turn a 0.01 rad sim deviation into an input of 100.
    train = np.column_stack([np.linspace(-1, 1, 200), 0.3 + 1e-4 * np.sin(np.arange(200))])
    with pytest.raises(ValueError, match=r"dimensions \[1\] barely vary"):
        NormStats.fit(train)


def test_rare_binary_gripper_value_survives_roundtrip():
    gripper = np.full(1000, -1.0)
    gripper[:5] = 1.0  # open in 0.5% of frames
    stats = NormStats.fit(gripper[:, None])
    a = np.array([[1.0], [-1.0]])
    np.testing.assert_allclose(decode(encode(a, stats), stats), a, atol=1e-12)


@settings(max_examples=200, deadline=None)
@given(
    train=arrays(np.float64, (64, 3), elements=st.floats(-10, 10, allow_nan=False, width=32)),
    a=arrays(np.float64, (5, 3), elements=st.floats(-50, 50, allow_nan=False)),
)
def test_roundtrip_property_anywhere(train, a):
    std = train.std(axis=0)
    if ((std >= EPS) & (std < MIN_STD)).any():
        with pytest.raises(ValueError, match="barely vary"):
            NormStats.fit(train)
        return
    stats = NormStats.fit(train)
    expect = np.where(stats.std < EPS, stats.mean, a)  # a dimension narrower than EPS is treated as constant
    np.testing.assert_allclose(decode(encode(a, stats), stats), expect, atol=1e-9, rtol=1e-9)
