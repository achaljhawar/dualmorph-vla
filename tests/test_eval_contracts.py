"""01 §7.7 evaluation reproducibility + Day-0 render findings, enforced in the evaluators."""

import pytest

from tests._todo import pending, todo


@pytest.mark.slow
@todo("Phase 1", "RoboTwin evaluator forces the OptiX denoiser")
def test_robotwin_eval_uses_optix_and_passes_render_parity():
    pending("eval_robotwin sets ROBOTWIN_RT_DENOISER; frame-0 MAE within RENDER_PARITY_MAE on 5 tasks")


@pytest.mark.slow
@todo("Phase 1", "LIBERO evaluator renders at dataset size, applies rot180, passes render parity")
def test_libero_eval_render_matches_training_frames():
    # Day 0: LeRobot renders 360x360 by default; rendering at the 256x256 training size lifted
    # lerobot/smolvla_libero on LIBERO-Spatial from 79/100 to 85/100.
    pending("eval_libero renders at EMBODIMENTS['franka'].image_hw and rotates 180 deg before the policy")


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


@pytest.mark.slow
@todo("Phase 2", "render-gap interaction check (01a §6, pre-registered 2026-12-09)")
def test_render_gap_penalty_computed_on_spark_rerendered_heldout_frames():
    # Day 0: after OptiX, Spark wrist renders still differ from RoboTwin dataset frames (MAE ~3.5).
    pending(
        "open-loop error on dataset vs Spark-rendered frames of replay-successful held-out episodes; "
        "same K=8 noise draws; G = difference, logged per checkpoint"
    )
