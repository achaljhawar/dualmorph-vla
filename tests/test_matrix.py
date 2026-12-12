"""The matrix: what is run, in which order, and when the expert-first block is skipped (01a §7-§8)."""

import json
from pathlib import Path

import pytest

from dualmorph import matrix
from dualmorph.config import TrainConfig
from dualmorph.matrix import Matrix
from dualmorph.plan import Plan

PLAN = Plan(steps=10000, euler_steps=10, e_star="aloha")


def test_the_whole_matrix_is_36_distinct_runs():
    ef = PLAN.expert_first_block(["franka", "aloha"])
    runs = [*PLAN.coupled_block(), *ef, *PLAN.exploratory_block()]
    assert [len(PLAN.coupled_block()), len(ef), len(PLAN.exploratory_block())] == [15, 15, 6]
    assert len({c.name for c in runs}) == 36
    assert len({(c.routing, c.topology, c.embodiments, c.seed) for c in runs}) == 36
    assert 99 not in {c.seed for c in runs}  # the pilot's seed


def test_runs_follow_the_spec():
    (ef, *_) = [c for c in PLAN.expert_first_block(["aloha"]) if c.topology == "unified_sep_expert"]
    # N = 10,000 constant-rate steps, then a 1,000-step cool-down (01a amendment, 2026-12-12)
    assert (ef.switch_step, ef.ef_ramp_steps, ef.steps, ef.cooldown_steps, ef.batch_per_embodiment) == (
        2200,
        500,
        11000,
        1000,
        32,
    )
    from dualmorph.config import branch_config

    pilot = TrainConfig.from_yaml("configs/pilot_cp_usep.yaml")
    for n in (5000, 7500, 10000, 15000, 20000):  # the pilot's 1,500 warmup steps at every N
        c = Plan(steps=n, euler_steps=4, e_star="franka").coupled_block()[0]
        assert c.warmup_steps == 1500 and c.cooldown_steps == round(0.1 * n) and c.steps == n + c.cooldown_steps
        # the run planned with N = n has the schedule of the pilot's cool-down branch at n
        b = branch_config(pilot, n, 0.1)
        assert (b.steps, b.cooldown_steps, b.warmup_steps, b.optim.schedule) == (
            c.steps,
            c.cooldown_steps,
            1500,
            "constant",
        )
    assert all(c.optim.lr_vlm == 1e-5 and c.optim.lr_expert == 1e-4 for c in PLAN.coupled_block())


def test_every_three_runs_complete_a_seed():
    for i in range(0, 15, 3):
        trio = PLAN.coupled_block()[i : i + 3]
        assert len({c.seed for c in trio}) == 1 and len({c.topology for c in trio}) == 2


def test_the_expert_first_block_covers_only_the_bodies_with_interference():
    assert PLAN.expert_first_block([]) == []
    names = [c.name for c in PLAN.expert_first_block(["aloha"])]
    assert len(names) == 10 and not any("_sf_" in n for n in names)


def test_a_plan_survives_the_disk(tmp_path):
    f = tmp_path / "plan.json"
    f.write_text(PLAN.model_dump_json())
    assert Plan.load(f) == PLAN


# --- the launcher, with training and evaluation faked ---


@pytest.fixture
def fake(monkeypatch, tmp_path):
    """Runs that take no time. `rates(cfg, embodiment)` is the success rate; names in `broken` fail."""

    class Fake:
        def __init__(self):
            self.trained: list[str] = []
            self.broken: set[str] = set()
            self.interference: set[str] = set()
            self.aloha: dict[int, float] = {}  # seed -> what CP U-sep gains there

        def rate(self, name: str, e: str, seed: int) -> float:
            bad = e in self.interference and name.startswith("cp_usep")
            if self.aloha and name.startswith("cp_usep"):
                return 60 + (self.aloha[seed] if e == "aloha" else 0)
            return 60 + 0.5 * seed * ("usep" in name) - 10 * bad

        def train(self, cfg: TrainConfig, root: Path) -> bool:
            self.trained.append(cfg.name)
            if cfg.name in self.broken:
                return False
            d = root / "runs" / cfg.name
            d.mkdir(parents=True, exist_ok=True)
            h4 = {k: [1.0] * 16 for k in ("h4_cross", "h4_within_franka", "h4_within_aloha")}
            (d / "log.jsonl").write_text(
                json.dumps({"step": 0, "git_sha": "abc"}) + "\n" + json.dumps({"step": 9999, **h4}) + "\n"
            )
            (d / f"step_{cfg.steps}.pt").touch()
            return True

        def evaluate(self, ckpt: Path, out: Path, *, euler_steps: int, episodes: int) -> bool:
            assert ckpt.exists() and euler_steps == 10 and episodes == 30
            out.mkdir(parents=True)
            name = out.parent.name
            (cfg,) = [c for c in ALL if c.name == name]
            success = {e: {"t": [i < 10 * self.rate(name, e, cfg.seed) for i in range(1000)]} for e in cfg.embodiments}
            (out / "success.json").write_text(json.dumps(success))
            loop = {e: {"mean": 1.0, "min": 1.0, "frames": 1, "render_gap": 0.0} for e in cfg.embodiments}
            (out / "open_loop.json").write_text(json.dumps(loop))
            return True

    f = Fake()
    monkeypatch.setattr(matrix, "train_job", f.train)
    monkeypatch.setattr(matrix, "eval_job", f.evaluate)
    (tmp_path / "evals").mkdir()
    return f


ALL = [*PLAN.extended().coupled_block(), *PLAN.expert_first_block(["franka", "aloha"]), *PLAN.exploratory_block()]


def test_without_interference_the_expert_first_block_is_skipped(fake, tmp_path):
    assert Matrix(PLAN, tmp_path).run() == 0
    assert fake.trained == [c.name for c in (*PLAN.coupled_block(), *PLAN.exploratory_block())]
    assert "skipping the expert-first block" in (tmp_path / "evals/matrix.log").read_text()


def test_with_interference_the_expert_first_block_is_run(fake, tmp_path):
    fake.interference = {"aloha"}
    assert Matrix(PLAN, tmp_path).run() == 0
    want = [*PLAN.coupled_block(), *PLAN.expert_first_block(["aloha"]), *PLAN.exploratory_block()]
    assert fake.trained == [c.name for c in want]
    report = json.loads((tmp_path / "evals/report.json").read_text())
    assert report["h1"]["interference"] == ["aloha"] and report["h2"]["aloha"]["verdict"] == "mitigation"


INCONCLUSIVE = dict(enumerate((-12, 4, -10, 3, -9)))
EXTRA = PLAN.extended().coupled_block()[15:]


def test_an_inconclusive_h1_adds_five_seeds(fake, tmp_path):
    fake.aloha = {**INCONCLUSIVE, 5: 12, 6: -4, 7: 10, 8: -3, 9: 9}  # averages out to zero
    assert Matrix(PLAN, tmp_path).run() == 0
    assert len(EXTRA) == 15 and {c.seed for c in EXTRA} == {5, 6, 7, 8, 9}
    assert fake.trained == [c.name for c in (*PLAN.coupled_block(), *EXTRA, *PLAN.exploratory_block())]
    h1 = json.loads((tmp_path / "evals/h1.json").read_text())
    assert h1["effect"]["aloha"]["n"] == 10 and not h1["extra_seeds_pending"]
    fake.trained.clear()
    assert Matrix(PLAN, tmp_path).run() == 0 and fake.trained == []


def test_after_the_extra_seeds_the_expert_first_block_waits_for_the_owner(fake, tmp_path):
    fake.aloha = {**INCONCLUSIVE, 5: -10, 6: -9, 7: -11, 8: -10, 9: -10}
    assert Matrix(PLAN, tmp_path).run() == 0
    assert not any(n.startswith("ef_") for n in fake.trained)
    assert "rerun with --expert-first" in (tmp_path / "evals/matrix.log").read_text()
    assert len(Matrix(PLAN, tmp_path).status().splitlines()) == 30 + 6
    fake.trained.clear()
    assert Matrix(PLAN, tmp_path, expert_first=True).run() == 0
    assert fake.trained == [c.name for c in PLAN.expert_first_block(["aloha"])]  # seeds 0 to 4 only
    report = json.loads((tmp_path / "evals/report.json").read_text())
    assert report["h2"]["aloha"]["gap"]["n"] == 5


def test_a_failed_extra_seed_blocks_the_decision(fake, tmp_path):
    fake.aloha = {**INCONCLUSIVE, 5: -10, 6: -9, 7: -11, 8: -10, 9: -10}
    fake.broken = {"cp_sa_s7"}
    assert Matrix(PLAN, tmp_path).run() == 1
    assert json.loads((tmp_path / "evals/h1.json").read_text())["extra_seeds_pending"]
    assert not any(n.startswith("cp_ushared") for n in fake.trained)


def test_a_restarted_matrix_repeats_nothing(fake, tmp_path):
    Matrix(PLAN, tmp_path).run()
    fake.trained.clear()
    assert Matrix(PLAN, tmp_path).run() == 0
    assert fake.trained == []


def test_one_failing_run_does_not_stop_the_others_but_blocks_the_decision(fake, tmp_path):
    fake.broken = {"cp_sa_s1"}
    m = Matrix(PLAN, tmp_path)
    assert m.run() == 1
    assert fake.trained == [c.name for c in PLAN.coupled_block()]  # all 15, nothing past the decision
    assert not (tmp_path / "evals/h1.json").exists()
    fake.broken, fake.trained = set(), []
    assert m.run() == 0
    assert fake.trained[0] == "cp_sa_s1" and len(fake.trained) == 1 + 6


def test_two_launchers_cannot_run_at_once(fake, tmp_path):
    f = tmp_path / "plan.json"
    f.write_text(PLAN.model_dump_json())
    with matrix._lock(tmp_path), pytest.raises(BlockingIOError):
        matrix.main(["--plan", str(f), "--root", str(tmp_path)])


def test_status(fake, tmp_path, capsys):
    f = tmp_path / "plan.json"
    f.write_text(PLAN.model_dump_json())
    d = tmp_path / "runs/cp_sa_s0"
    d.mkdir(parents=True)
    (d / "log.jsonl").write_text('{"step": 400, "loss": 1.0}\n')
    fake.train(ALL[0], tmp_path)
    out = tmp_path / "evals/cp_sf_s0/step_11000"
    fake.evaluate(d.parent / "cp_sf_s0/step_11000.pt", out, euler_steps=10, episodes=30)
    assert matrix.main(["--plan", str(f), "--root", str(tmp_path), "--status"]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert lines[0].split(maxsplit=1) == ["cp_sf_s0", "franka 60.0%"]
    assert lines[1].split(maxsplit=1) == ["cp_sa_s0", "training, step 400 of 11000"]
    assert lines[2].split(maxsplit=1) == ["cp_usep_s0", "waiting"] and len(lines) == 21


@pytest.mark.parametrize("log", ["", '{"step": 400, "loss": 1.0}\n{"step": 60', '{"step": 400}\n'])
def test_status_survives_a_log_cut_short_by_a_crash(tmp_path, log):
    cfg = PLAN.coupled_block()[0]
    f = tmp_path / "runs" / cfg.name / "log.jsonl"
    f.parent.mkdir(parents=True)
    f.write_text(log)
    assert Matrix(PLAN, tmp_path).state(cfg) == (f"training, step {400 if log else 0} of {cfg.steps}")
