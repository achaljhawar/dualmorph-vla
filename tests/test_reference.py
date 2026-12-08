"""01 §7.4 component-level differential tests against LeRobot SmolVLA, and harness parity."""

import pytest

from tests._todo import pending, todo


@todo("Phase 2", "flow-matching loss matches LeRobot SmolVLA on identical tensors")
def test_flow_loss_matches_lerobot():
    pending("flow loss")


@todo("Phase 2", "tau sampler matches LeRobot SmolVLA")
def test_tau_sampler_matches_lerobot():
    pending("tau sampler")


@todo("Phase 2", "Euler sampler matches LeRobot SmolVLA")
def test_euler_sampler_matches_lerobot():
    pending("euler sampler")


@pytest.mark.slow
@todo("Phase 1", "harness parity: released SmolVLA LIBERO ckpt through our evaluator")
def test_harness_parity_smolvla_libero():
    pending("reproduce published success within CI (Day 0: lerobot-eval gave 79% on Spatial vs ~90% published)")
