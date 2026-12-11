"""The pre-registered statistics (01a §5-§6), on made-up results with known answers."""

import dataclasses
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from scipy import stats

from dualmorph import analysis
from dualmorph.analysis import Results, conflict, detectable_effect, gradient_sums, holm, lower_bound, t_test
from dualmorph.config import ROBOTWIN_CHANCE_TASKS, ROBOTWIN_TASKS
from dualmorph.plan import Plan

PLAN = Plan(steps=100, euler_steps=10, e_star="aloha", warmup_steps=40, ef_ramp_steps=10)


# --- the tests themselves: values from a t table, or worked by hand ---


def test_paired_t_test_matches_a_worked_example():
    # d = -3..-7: mean -5, sd sqrt(2.5), t = -5 / (sd / sqrt 5) = -7.0711 on 4 df
    t = t_test([-6.0, -4.0, -5.0, -7.0, -3.0])
    assert (t.n, t.mean) == (5, -5.0) and t.sd == pytest.approx(1.5811, abs=1e-4)
    assert t.p == pytest.approx(0.00211, abs=1e-5)
    assert (t.low, t.high) == pytest.approx((-5 - 2.7764 * 0.70711, -5 + 2.7764 * 0.70711), abs=1e-3)
    assert t_test([-6.0, -4.0, -5.0, -7.0, -3.0], "less").p == pytest.approx(t.p / 2)
    assert t_test([-6.0, -4.0, -5.0, -7.0, -3.0], "greater").p == pytest.approx(1 - t.p / 2)


def test_identical_seeds_give_a_p_value_rather_than_nan():
    assert t_test([0.0, 0.0]).p == 1.0
    assert t_test([-2.0, -2.0]).p == 0.0 and t_test([-2.0, -2.0], "greater").p == 1.0


def test_holm():
    assert holm({"a": 0.01, "b": 0.04}) == pytest.approx({"a": 0.02, "b": 0.04})
    assert holm({"a": 0.04, "b": 0.03}) == pytest.approx({"a": 0.06, "b": 0.06})  # stays monotone
    assert holm({"a": 0.03}) == {"a": 0.03}


def test_lower_bound_is_one_sided():
    assert lower_bound([-6.0, -4.0, -5.0, -7.0, -3.0], 0.05) == pytest.approx(-5 - 2.1318 * 0.70711, abs=1e-3)


def test_detectable_effect():
    # Power simulated with 2 million draws at the Holm level: 0.800 for both.
    assert detectable_effect(1.0, 5) == pytest.approx(2.05, abs=0.01)
    assert detectable_effect(3.0, 3) == pytest.approx(3 * 4.62, abs=0.03)


# --- hypotheses ---


def _write(root: Path, name: str, rates: dict[str, float], gap: float = 0.0) -> None:
    d = root / "evals" / name / "step_100"
    d.mkdir(parents=True)
    tasks = {e: {"t": [i < 10 * rate for i in range(1000)]} for e, rate in rates.items()}
    (d / "success.json").write_text(json.dumps(tasks))
    loop: dict[str, dict[str, float]] = {e: {"mean": 1.0, "min": 0.5, "frames": 9} for e in rates}
    if "aloha" in loop:
        loop["aloha"]["render_gap"] = gap
    (d / "open_loop.json").write_text(json.dumps(loop))


NOISE = (0.0, 1.0, -1.0, 0.5, -0.5)


def _block(root: Path, routing: str, effect: dict[str, float], specialist: float = 60.0, gap: float = 0.0):
    """One matrix block: U-sep is `effect` points from each specialist, give or take a little."""
    for k, n in zip(PLAN.seeds, NOISE, strict=True):
        _write(root, f"{routing}_sf_s{k}", {"franka": specialist + k})
        _write(root, f"{routing}_sa_s{k}", {"aloha": specialist - k}, gap=0.01 * n)
        unified = {"franka": specialist + k + effect["franka"] + n, "aloha": specialist - k + effect["aloha"] - n}
        _write(root, f"{routing}_usep_s{k}", unified, gap=gap + 0.02 * n)


def test_h1_finds_interference_in_the_body_that_loses(tmp_path):
    _block(tmp_path, "cp", {"franka": 0.0, "aloha": -8.0})
    out = analysis.h1(Results(PLAN, tmp_path))
    assert out["interference"] == ["aloha"]
    assert out["effect"]["aloha"]["mean"] == pytest.approx(-8.0) and out["effect"]["aloha"]["p_holm"] < 0.01
    assert out["effect"]["franka"]["p"] == pytest.approx(1.0)
    assert not out["safe"]  # aloha may be more than 5 points worse
    assert out["direction"] == {"predicted": "aloha", "observed": "aloha", "correct": True}


def test_a_significant_gain_is_not_interference_and_counts_as_safe(tmp_path):
    _block(tmp_path, "cp", {"franka": 4.0, "aloha": 0.0})
    out = analysis.h1(Results(PLAN, tmp_path))
    assert out["interference"] == [] and out["safe"]
    assert out["effect"]["franka"]["p_holm"] < 0.01
    assert out["direction"]["observed"] == "aloha"


def test_tasks_that_luck_can_pass_do_not_count():
    tasks = {"open_microwave": [True] * 30, "stack_blocks_two": [False] * 20 + [True] * 10}
    assert analysis.success_rate(tasks) == pytest.approx(100 / 3)
    assert analysis.success_rate_all_tasks(tasks) == pytest.approx(200 / 3)
    assert analysis.success_rate({"libero_goal/0": [True, False]}) == 50.0


def test_the_main_aloha_score_is_11_of_the_16_tasks():
    assert len(analysis.main_tasks({t: [True] for t in ROBOTWIN_TASKS})) == 11
    assert len(ROBOTWIN_TASKS) == 16 and set(ROBOTWIN_CHANCE_TASKS) < set(ROBOTWIN_TASKS)


def _coupled(root: Path, seeds: Sequence[int], aloha: Sequence[float]) -> None:
    for k, d in zip(seeds, aloha, strict=True):
        _write(root, f"cp_sf_s{k}", {"franka": 60.0})
        _write(root, f"cp_sa_s{k}", {"aloha": 60.0})
        _write(root, f"cp_usep_s{k}", {"franka": 60.0, "aloha": 60.0 + d})


NOISY = (-12.0, 4.0, -10.0, 3.0, -9.0)  # mean -4.8, sd 7.6: p = 0.23


def test_an_inconclusive_h1_waits_for_the_extra_seeds_and_then_uses_all_ten(tmp_path):
    r = Results(PLAN, tmp_path)
    _coupled(tmp_path, PLAN.seeds, NOISY)
    verdict, pending = analysis.h1_decision(r)
    assert pending and analysis.inconclusive(verdict)
    _coupled(tmp_path, PLAN.extra_seeds[:4], [-10.0, -9.0, -11.0, -10.0])
    assert analysis.h1_decision(r)[1]  # four of the five are not enough
    _coupled(tmp_path, PLAN.extra_seeds[4:], [-10.0])
    verdict, pending = analysis.h1_decision(r)
    assert not pending and verdict["interference"] == ["aloha"]
    assert verdict["effect"]["aloha"]["n"] == 10 and verdict["effect"]["aloha"]["mean"] == pytest.approx(-7.4)
    assert verdict["first_look"]["effect"]["aloha"]["n"] == 5


@pytest.mark.parametrize("aloha", [(-9.0, -8.0, -7.0, -8.5, -7.5), (0.0, 1.0, -1.0, 0.5, -0.5)])
def test_a_clear_h1_needs_no_extra_seeds(tmp_path, aloha):
    """Interference, or safe."""
    _coupled(tmp_path, PLAN.seeds, aloha)
    assert not analysis.h1_decision(Results(PLAN, tmp_path))[1]


def test_looking_twice_at_h1_keeps_both_false_claims_within_5_percent():
    rng = np.random.default_rng(0)
    cases = [  # the worst case has the other body far from both claims, and so much noise that one look rarely decides
        (sd, mu, claim)
        for sd in (3.0, 6.0, 100.0)
        for other in (0.0, 10 * sd)
        for mu, claim in (((other, 0.0), "interference"), ((other, -5.0), "safe"))
    ]
    for rho in (-0.9, 0.0, 0.9):
        for sd, mu, claim in cases:
            x = rng.standard_normal((200_000, 2, 10))
            x[:, 1] = rho * x[:, 0] + np.sqrt(1 - rho**2) * x[:, 1]
            x = np.asarray(mu)[None, :, None] + sd * x
            first, second = _look(x[:, :, :5], analysis.ALPHA), _look(x, analysis.SECOND_LOOK_ALPHA)
            extended = ~(first["interference"] | first["safe"])
            wrong = np.where(extended, second[claim], first[claim])
            assert wrong.mean() < 0.051, (claim, sd, mu, rho)  # 0.05 and the simulation's own error


def _look(x: np.ndarray, alpha: float) -> dict[str, np.ndarray]:
    """analysis.h1 over many experiments at once: x is (experiments, 2 bodies, seeds)."""
    n = x.shape[2]
    mean, se = x.mean(2), x.std(2, ddof=1) / np.sqrt(n)
    p = 2 * stats.t.sf(np.abs(mean / se), n - 1)
    low = mean - stats.t.ppf(1 - analysis.SAFE_ALPHA, n - 1) * se
    smaller, larger = p.min(1), p.max(1)
    holm_p = np.where(p == smaller[:, None], 2 * smaller[:, None], np.maximum(2 * smaller, larger)[:, None])
    return {"interference": ((holm_p < alpha) & (mean < 0)).any(1), "safe": (low > -analysis.EQUIVALENCE_MARGIN).all(1)}


def test_h4_keeps_its_five_seeds_when_h1_needed_ten(tmp_path):
    _coupled(tmp_path, PLAN.extended().seeds, (*NOISY, -10.0, -9.0, -11.0, -10.0, -10.0))
    _logs(tmp_path, cross=-1.0)
    for k in PLAN.extra_seeds:
        for arm in ("sf", "sa", "usep"):
            d = tmp_path / f"runs/cp_{arm}_s{k}"
            d.mkdir(parents=True)
            (d / "log.jsonl").write_text(json.dumps(_record(60, 1.0)) + "\n")
    out = analysis.report(Results(PLAN, tmp_path))
    assert out["h1"]["effect"]["aloha"]["n"] == 10 and out["render_gap"]["h1"]["n"] == 10
    assert out["h4"]["network"]["test"]["n"] == 5 and out["h4"]["network"]["confirmed"]
    assert out["h4_all_seeds_descriptive"]["network"]["test"]["n"] == 10
    assert out["h2"] is None and out["h1"]["interference"] == ["aloha"]


def test_h2_needs_a_smaller_gap_and_a_better_unified_model(tmp_path):
    cp = {"franka": 0.0, "aloha": -8.0}
    for name, ef, specialist, verdict in (
        ("helps", -1.0, 60.0, "mitigation"),
        ("only the specialist got worse", -1.0, 53.0, "under-adaptation"),  # 7 points off both
        ("does nothing", -8.0, 60.0, "inconclusive"),
    ):
        _block(tmp_path / name, "cp", cp)
        _block(tmp_path / name, "ef", {"franka": 0.0, "aloha": ef}, specialist)
        out = analysis.h2(Results(PLAN, tmp_path / name), ["aloha"])
        assert out["aloha"]["verdict"] == verdict, name
    assert list(out) == ["aloha"]


def test_h2_holds_every_verdict_to_the_same_corrected_level(tmp_path):
    """With two bodies, a gap significant only before Holm is inconclusive, not under-adaptation."""
    r = Results(PLAN, tmp_path)
    _block(tmp_path, "cp", {"franka": 0.0, "aloha": 0.0})
    _block(tmp_path, "ef", {"franka": 0.0, "aloha": 0.0})
    real, calls = analysis.t_test, iter([0.03, 0.5, 0.6, 0.5])  # franka gap, unified, aloha gap, unified

    def fake(d: Any, side: Any = "two-sided") -> Any:
        return dataclasses.replace(real(d, side), p=next(calls))

    with pytest.MonkeyPatch.context() as m:
        m.setattr(analysis, "t_test", fake)
        out = analysis.h2(r, ["franka", "aloha"])
    assert out["franka"]["verdict"] == "inconclusive"


def test_h2_runs_without_the_specialist_of_a_body_that_showed_no_interference(tmp_path):
    _block(tmp_path, "cp", {"franka": 0.0, "aloha": -8.0})
    _block(tmp_path, "ef", {"franka": 0.0, "aloha": -1.0})
    for k in PLAN.seeds:
        for f in (tmp_path / f"evals/ef_sf_s{k}/step_100").iterdir():
            f.unlink()
    _logs(tmp_path, cross=-1.0)
    out = analysis.report(Results(PLAN, tmp_path))
    assert out["h2"]["aloha"]["verdict"] == "mitigation"


def test_render_gap_caveat(tmp_path):
    _block(tmp_path / "same", "cp", {"franka": 0.0, "aloha": 0.0})
    _block(tmp_path / "biased", "cp", {"franka": 0.0, "aloha": 0.0}, gap=0.3)
    assert not analysis.render_gap(Results(PLAN, tmp_path / "same"), [], PLAN.seeds)["h1"]["caveat"]
    assert analysis.render_gap(Results(PLAN, tmp_path / "biased"), [], PLAN.seeds)["h1"]["caveat"]


# --- H4 ---


def _record(step: int, cross: float, f: float = 4.0, a: float = 1.0, **kw: Any) -> dict[str, Any]:
    return {"step": step, "h4_cross": [cross] * 16, "h4_within_franka": [f] * 16, "h4_within_aloha": [a] * 16, **kw}


def test_conflict_averages_steps_and_sums_layers_before_the_ratio():
    """A step whose denominator is negative would break a per-step ratio; pooled, it only adds noise."""
    log = [_record(40, -1.0), _record(60, -1.0, f=-2.0), _record(80, -1.0, f=10.0)]
    sums = gradient_sums(log, 40)
    assert conflict(sums, slice(None)) == pytest.approx(-1.0 / np.sqrt(4.0 * 1.0))


def test_gradients_before_the_end_of_warmup_do_not_count():
    log = [_record(0, 99.0), _record(20, 99.0), _record(40, -1.0), {"step": 99, "loss": 1.0}]
    assert conflict(gradient_sums(log, 40), slice(None)) == pytest.approx(-0.5)
    with pytest.raises(ValueError, match="40"):
        gradient_sums(log[:2], 40)


def test_a_non_positive_denominator_gates_the_seed_out():
    assert conflict(gradient_sums([_record(40, -1.0, f=-1.0)], 40), slice(None)) is None


def _logs(root: Path, cross: float, upper: float | None = None, gate_seed: int | None = None) -> None:
    for k, n in zip(PLAN.seeds, NOISE, strict=True):
        c = cross + 0.1 * n
        rec = _record(60, c)
        rec["h4_cross"] = [c] * 8 + [c if upper is None else upper + 0.1 * n * (k % 2)] * 8
        if k == gate_seed:
            rec["h4_within_franka"] = [-1.0] * 16
        d = root / f"runs/cp_usep_s{k}"
        d.mkdir(parents=True)
        lines = [{"step": 0, "git_sha": "abc"}, _record(0, 5.0), rec]
        (d / "log.jsonl").write_text("".join(json.dumps(x) + "\n" for x in lines))
        for other in (f"cp_sf_s{k}", f"cp_sa_s{k}", f"ef_sa_s{k}", f"ef_usep_s{k}"):
            (root / "runs" / other).mkdir()
            (root / "runs" / other / "log.jsonl").write_text(json.dumps(lines[0]) + "\n")


def test_h4_conflict_and_its_layer_contrast(tmp_path):
    _logs(tmp_path / "a", cross=-0.4, upper=-1.6)
    out = analysis.h4(Results(PLAN, tmp_path / "a"))
    assert out["network"]["confirmed"] and out["layers"]["confirmed"]
    assert out["network"]["sign_test_p"] == pytest.approx(1 / 32)  # all five seeds negative
    assert out["network"]["test"]["mean"] == pytest.approx(-0.5, abs=0.05)

    _logs(tmp_path / "b", cross=1.0, upper=-0.5)  # no conflict overall: the contrast is not tested
    out = analysis.h4(Results(PLAN, tmp_path / "b"))
    assert not out["network"]["confirmed"]
    assert out["layers"]["test"]["p"] < 0.05 and not out["layers"]["confirmed"]

    _logs(tmp_path / "c", cross=-1.0, gate_seed=3)
    out = analysis.h4(Results(PLAN, tmp_path / "c"))
    assert out["network"]["gated_out"] == [3] and out["network"]["test"]["n"] == 4


def test_gradient_norm_share():
    log = [
        {"step": 0, "h4_cross": [0.0], "h4_sqnorm_franka": [[99.0], [99.0]], "h4_sqnorm_aloha": [[0.0], [0.0]]},
        {
            "step": 50,
            "h4_cross": [0.0, 0.0],
            "h4_sqnorm_franka": [[4.0, 4.0], [5.0, 5.0]],  # |g|^2 = 8 and 10: 9, so a norm of 3
            "h4_sqnorm_aloha": [[0.5, 0.5], [0.5, 0.5]],  # 1
        },
    ]
    assert analysis.gradient_norm_share(log, 40) == pytest.approx({"franka": 0.75, "aloha": 0.25})


def test_report_is_json_and_lists_the_code_versions(tmp_path):
    _block(tmp_path, "cp", {"franka": 0.0, "aloha": -8.0})
    _logs(tmp_path, cross=-1.0)
    for arm in ("sf", "sa"):
        (tmp_path / f"runs/cp_{arm}_s0/log.jsonl").write_text('{"step": 0, "git_sha": "def"}\n')
    out = json.loads(json.dumps(analysis.report(Results(PLAN, tmp_path))))
    assert out["h2"] is None  # the expert-first runs are not there yet
    assert out["code_versions"]["def"] == ["cp_sa_s0", "cp_sf_s0"] and len(out["code_versions"]["abc"]) == 13
