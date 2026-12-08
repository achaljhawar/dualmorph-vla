"""Invariant #11 (01 §7.3): per-embodiment quantile action normalization, [q01, q99] -> [-1, 1]."""

import numpy as np
from hypothesis import given, settings
from hypothesis import strategies as st
from hypothesis.extra.numpy import arrays

from dualmorph.data.normalize import EPS, QuantileStats, decode, encode


def test_roundtrip_within_fitted_range():
    rng = np.random.default_rng(0)
    train = rng.normal(size=(1000, 7)) * [0.5, 0.5, 0.5, 0.1, 0.1, 0.1, 1.0]
    stats = QuantileStats.fit(train)
    a = np.array([[0.1, -0.2, 0.3, 0.05, -0.01, 0.0, 0.4]])
    np.testing.assert_allclose(decode(encode(a, stats), stats), a, atol=1e-6)


def test_constant_dimension_encodes_to_zero_and_decodes_back():
    train = np.column_stack([np.linspace(-1, 1, 200), np.full(200, 0.25)])
    stats = QuantileStats.fit(train)
    y = encode(np.array([[0.0, 0.25]]), stats)
    assert y[0, 1] == 0.0
    assert decode(y, stats)[0, 1] == 0.25


def test_outliers_clip_to_unit_interval():
    stats = QuantileStats.fit(np.linspace(0.0, 1.0, 10001)[:, None])  # q01 = 0.01, q99 = 0.99
    np.testing.assert_allclose(encode(np.array([[5.0], [-5.0], [0.5]]), stats), [[1.0], [-1.0], [0.0]], atol=1e-12)


def test_rare_binary_gripper_value_survives_roundtrip():
    gripper = np.full(1000, -1.0)
    gripper[:5] = 1.0  # open in 0.5% of frames: q99 alone would call this dimension constant
    stats = QuantileStats.fit(gripper[:, None])
    a = np.array([[1.0], [-1.0]])
    np.testing.assert_array_equal(decode(encode(a, stats), stats), a)


@settings(max_examples=200, deadline=None)
@given(
    train=arrays(np.float64, (64, 3), elements=st.floats(-10, 10, allow_nan=False, width=32)),
    u=arrays(np.float64, (5, 3), elements=st.floats(0, 1)),
)
def test_roundtrip_property_inside_fitted_range(train, u):
    stats = QuantileStats.fit(train)
    a = stats.q01 + u * (stats.q99 - stats.q01)  # any action inside [q01, q99]
    # contract: exact up to EPS; a dimension narrower than EPS is treated as constant
    np.testing.assert_allclose(decode(encode(a, stats), stats), a, atol=EPS, rtol=1e-9)
