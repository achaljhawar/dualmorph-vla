"""Typed config: illegal experiment configs are unrepresentable (01 §7.1); Day-0 constants pinned."""

import pytest
from pydantic import ValidationError

from dualmorph.config import (
    EMBODIMENTS,
    H_MAX,
    ROBOTWIN_INFEASIBLE_ON_SPARK,
    ROBOTWIN_TASKS,
    TrainConfig,
    assert_matched_design,
)

BASE = dict(name="t", seed=0, steps=1000)
USEP = dict(BASE, routing="coupled", topology="unified_sep_expert", embodiments=("franka", "aloha"))


def cfg(**kw):
    return TrainConfig(**{**USEP, **kw})


def spec(e, **kw):
    return TrainConfig(**{**USEP, "topology": "specialist", "embodiments": (e,), **kw})


def test_day0_interface_constants():
    f, a = EMBODIMENTS["franka"], EMBODIMENTS["aloha"]
    assert (f.state_dim, f.action_dim, f.n_views, f.horizon) == (8, 7, 2, 16)
    assert (a.state_dim, a.action_dim, a.n_views, a.horizon) == (14, 14, 3, 13)
    assert f.image_transform == "rot180" and a.image_transform == "identity"
    assert f.image_codec == "standard" and a.image_codec == "robotwin_bitstream"
    assert H_MAX == 16


@pytest.mark.parametrize(
    "bad",
    [
        dict(routing="insulated"),
        dict(topology="shared"),
        dict(embodiments=("franka",)),
        dict(embodiments=("franka", "franka")),
        dict(embodiments=("franka", "ur5")),
        dict(expert_first_frac=0.2),
        dict(routing="expert_first"),
        dict(routing="expert_first", expert_first_frac=0.0),
        dict(routing="expert_first", expert_first_frac=1.0),
        dict(routing="expert_first", expert_first_frac=0.99),  # switch + 500-step ramp overruns
        dict(steps=0),
        dict(unknown_knob=1),
    ],
)
def test_illegal_configs_rejected(bad):
    with pytest.raises(ValidationError):
        cfg(**bad)


def test_specialist_needs_one_embodiment():
    with pytest.raises(ValidationError):
        TrainConfig(**{**USEP, "topology": "specialist"})


def test_expert_first_switch_step():
    c = cfg(routing="expert_first", expert_first_frac=0.2)
    assert c.switch_step == 200


def test_config_is_immutable():
    c = cfg()
    with pytest.raises(ValidationError):
        c.steps = 5


def test_config_hash_stable_and_sensitive():
    assert cfg().config_hash() == cfg().config_hash()
    assert cfg().config_hash() != cfg(seed=1).config_hash()


def test_matched_design_accepts_pair():
    assert_matched_design(cfg(), spec("franka"))
    assert_matched_design(cfg(), spec("aloha"))


@pytest.mark.parametrize(
    "diff",
    [
        dict(seed=1),
        dict(steps=999),
        dict(routing="frozen"),
        dict(batch_per_embodiment=16),
        dict(optim=dict(lr_vlm=2e-5)),
    ],
)
def test_matched_design_rejects_mismatch(diff):
    with pytest.raises(ValueError, match="mismatch"):
        assert_matched_design(cfg(), spec("franka", **diff))


def test_matched_design_argument_order():
    with pytest.raises(ValueError):
        assert_matched_design(spec("franka"), cfg())


def test_robotwin_task_set_is_16_feasible_tasks():
    assert len(set(ROBOTWIN_TASKS)) == len(ROBOTWIN_TASKS) == 16
    assert not set(ROBOTWIN_TASKS) & set(ROBOTWIN_INFEASIBLE_ON_SPARK)
