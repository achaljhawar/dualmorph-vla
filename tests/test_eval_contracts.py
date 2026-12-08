"""01 §7.7 evaluation reproducibility + Day-0 render findings, enforced in the evaluators."""

import pytest

from tests._todo import pending, todo


@pytest.mark.slow
@todo("Phase 1", "RoboTwin evaluator forces the OptiX denoiser")
def test_robotwin_eval_uses_optix_and_passes_render_parity():
    pending("eval_robotwin sets ROBOTWIN_RT_DENOISER; frame-0 MAE within RENDER_PARITY_MAE on 5 tasks")


@pytest.mark.slow
@todo("Phase 1", "LIBERO evaluator applies rot180 and passes render parity")
def test_libero_eval_orientation():
    pending("eval_libero rotates sim renders 180 deg before the policy sees them")


@todo("Phase 1", "paired initial states")
def test_identical_initial_states_across_conditions():
    pending("eval seed -> initial state is a pure function; identical across checkpoints")


@todo("Phase 1", "rollout logging for exact replay")
def test_rollout_saved_and_replayable():
    pending("each rollout stores seed, initial state and actions; replay reproduces the outcome")


@pytest.mark.slow
@todo("Phase 1", "re-evaluation determinism")
def test_reeval_same_success_count():
    pending("same checkpoint + same seeds gives an identical success count")
