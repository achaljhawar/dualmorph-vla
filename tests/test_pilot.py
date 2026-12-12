"""The pilot's decisions (01a §7): run length, Euler steps, e*."""

import pytest

from dualmorph.pilot import (
    OpenLoop,
    Pilot,
    Success,
    candidates,
    choose_steps,
    main_score,
    same_open_loop,
    same_success,
    success_interval,
)


def _success(franka: float, aloha: float) -> Success:
    """Rates in percent, over 20 x 30 LIBERO and 16 x 30 RoboTwin episodes."""

    def tasks(n_tasks: int, rate: float) -> dict[str, list[bool]]:
        wins = round(rate / 100 * 30 * n_tasks)
        flat = [i < wins for i in range(30 * n_tasks)]
        return {str(t): flat[t::n_tasks] for t in range(n_tasks)}  # wins spread evenly over tasks

    return {"franka": tasks(20, franka), "aloha": tasks(16, aloha)}


class Curve:
    def __init__(self, **at: tuple[float, float]):
        self.at = {int(k[1:]): v for k, v in at.items()}
        self.measured: list[int] = []

    def __call__(self, k: int) -> Success:
        self.measured.append(k)
        return _success(*self.at[k])


GRID = (7500, 10000, 15000, 20000)


def test_interval_of_a_success_rate():
    low, high = success_interval(_success(50, 50)["franka"])
    # 600 episodes at 50%: sd = sqrt(.25 / 600) = 2.04 points, so 50 +/- 4.0
    assert low == pytest.approx(46.0, abs=0.3) and high == pytest.approx(54.0, abs=0.3)


def test_n_is_the_smallest_checkpoint_as_good_as_the_last_on_both_bodies():
    curve = Curve(s7500=(40, 50), s10000=(68, 49), s15000=(70, 50), s20000=(70, 50), s30000=(70, 50))
    assert choose_steps(curve, GRID, 30000) == (10000, False)
    assert 15000 not in curve.measured  # an hour of evaluation that could not change the answer


def test_one_lagging_body_is_enough_to_need_more_steps():
    curve = Curve(s7500=(70, 30), s10000=(70, 40), s15000=(70, 49), s20000=(70, 50), s30000=(70, 50))
    assert choose_steps(curve, GRID, 30000) == (15000, False)


def test_no_plateau_caps_n_at_20k():
    curve = Curve(s7500=(70, 50), s20000=(70, 50), s30000=(70, 53.2))
    assert choose_steps(curve, GRID, 30000) == (20000, True)
    assert curve.measured == [30000, 20000]


def test_a_drop_from_20k_to_30k_is_a_plateau():
    curve = Curve(s7500=(70, 50), s20000=(70, 55), s30000=(70, 50))
    assert choose_steps(curve, GRID, 30000) == (7500, False)


def test_5k_is_rolled_out_only_if_its_open_loop_error_has_saturated():
    at = {5000: (1.04, 1.02), 7500: (1.0, 1.0), 10000: (1.0, 1.0), 15000: (1, 1), 20000: (1, 1), 30000: (1.0, 1.0)}

    def table(d) -> dict[int, OpenLoop]:
        return {k: {"franka": {"mean": float(f)}, "aloha": {"mean": float(a)}} for k, (f, a) in d.items()}

    assert candidates(table(at), 30000) == [5000, 7500, 10000, 15000, 20000]
    assert candidates(table({**at, 5000: (1.0, 1.08)}), 30000) == [7500, 10000, 15000, 20000]


def test_four_euler_steps_only_if_nothing_changes():
    def loop(f: float, a: float) -> OpenLoop:
        return {"franka": {"mean": f}, "aloha": {"mean": a}}

    assert same_open_loop(loop(1.005, 2.0), loop(1.0, 2.0))
    assert not same_open_loop(loop(1.0, 2.03), loop(1.0, 2.0))
    ten = _success(50, 50)
    assert same_success(ten, ten)
    assert not same_success(_success(50, 50.5), ten)  # 2 of 480 episodes


def test_tasks_that_luck_can_pass_decide_nothing():
    ten = _success(50, 50)
    lucky: Success = {"franka": ten["franka"], "aloha": {**ten["aloha"], "click_bell": [True] * 30}}
    assert not same_success(lucky, ten)
    assert same_success(main_score(lucky), ten)


def test_the_pilot_writes_the_plan(monkeypatch, tmp_path):
    from dualmorph.config import TrainConfig

    cfg = TrainConfig.from_yaml("configs/pilot_cp_usep.yaml")
    pilot = Pilot(tmp_path, cfg)
    curve = Curve(s7500=(60, 49), s10000=(70, 50), s20000=(70, 50), s30000=(70, 50))
    asked = []

    def result(step: int, part: str, euler_steps: int = 10, cooled: bool = True):
        asked.append((step, part, euler_steps, cooled))
        if part == "success":
            s = curve(step)
            luck = {"click_bell": [step == 7500] * 600}  # would make 7,500 steps look best
            return {**s, "aloha": {**s["aloha"], **luck}}
        err = 1.5 if step == 5000 else 1.1 if euler_steps == 4 else 1.0
        return {e: {"mean": err} for e in ("franka", "aloha")}

    log = [{"step": 2000, "h4_cross": [0], "h4_sqnorm_franka": [[1.0]] * 2, "h4_sqnorm_aloha": [[4.0]] * 2}]
    monkeypatch.setattr(pilot, "result", result)
    monkeypatch.setattr("dualmorph.pilot.train_job", lambda cfg, root, branch_from=None: True)
    monkeypatch.setattr("dualmorph.pilot.read_log", lambda d: log)
    plan, evidence = pilot.decide()
    assert (plan.steps, plan.euler_steps, plan.e_star, plan.horizon_limited) == (10000, 10, "franka", False)
    assert plan.exploratory and plan.warmup_steps == 1500
    assert (30000, "success", 4, True) not in asked  # its open-loop error already differs by 10%
    assert all(cooled for _, part, _, cooled in asked if part == "success")  # judged after their cool-down
    assert {k for k, part, _, cooled in asked if part == "open_loop" and not cooled} == {
        5000,
        7500,
        10000,
        15000,
        20000,
        30000,
    }
    assert evidence["success"][30000] == {"franka": 70.0, "aloha": 50.0}


def test_a_checkpoint_is_judged_by_its_cool_down_branch(monkeypatch, tmp_path):
    import json

    from dualmorph.config import TrainConfig

    cfg = TrainConfig.from_yaml("configs/pilot_cp_usep.yaml")
    assert cfg.branch_points == (5000, 7500, 10000, 15000, 20000, 30000) and cfg.cooldown_steps == 0
    trained, evaluated = [], []

    def train_job(c, root, branch_from=None):
        trained.append((c.name, c.steps, c.cooldown_steps, branch_from))
        (root / "runs" / c.name).mkdir(parents=True)
        (root / "runs" / c.name / f"step_{c.steps}.pt").touch()
        return True

    def eval_job(ckpt, out, euler_steps, episodes, only):
        evaluated.append((ckpt, only))
        out.mkdir(parents=True, exist_ok=True)
        (out / f"{only}.json").write_text(json.dumps({"ok": True}))
        return True

    monkeypatch.setattr("dualmorph.pilot.train_job", train_job)
    monkeypatch.setattr("dualmorph.pilot.eval_job", eval_job)
    pilot = Pilot(tmp_path, cfg)
    assert pilot.result(10000, "success") == {"ok": True}
    assert pilot.result(10000, "open_loop") == {"ok": True}  # the branch is trained once
    state = tmp_path / "runs" / "pilot_cp_usep_s99" / "state_10000.pt"
    assert trained == [("pilot_cp_usep_s99_cd10000", 11000, 1000, state)]
    branch = tmp_path / "runs" / "pilot_cp_usep_s99_cd10000" / "step_11000.pt"
    assert evaluated == [(branch, "success"), (branch, "open_loop")]
    pilot.result(5000, "open_loop", cooled=False)
    assert evaluated[-1] == (tmp_path / "runs" / "pilot_cp_usep_s99" / "step_5000.pt", "open_loop")
    assert len(trained) == 1
