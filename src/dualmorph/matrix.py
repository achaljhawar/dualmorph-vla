"""The unattended matrix: train and evaluate every run of the pre-registered plan, in order (01a §8).

python -m dualmorph.matrix [--plan configs/plan.json] [--root .] [--status] [--expert-first]

1. The coupled block, and from it the H1 decision. If that is inconclusive, five more seeds and H1 again.
2. The expert-first block, only if H1 found interference, and only for the embodiments it found it in. If
   H1 needed the extra seeds, their time is already spent: only with --expert-first.
3. The exploratory runs.
Rerun the same command after a crash or a reboot: finished work is skipped, interrupted work resumes.
"""

from __future__ import annotations

import argparse
import contextlib
import fcntl
import json
from collections.abc import Callable, Sequence
from datetime import datetime
from pathlib import Path
from typing import Any, TextIO

from dualmorph.analysis import Results, h1_decision, report, success_rate
from dualmorph.config import TrainConfig
from dualmorph.jobs import eval_job, train_job
from dualmorph.plan import Plan


class Matrix:
    def __init__(self, plan: Plan, root: Path, expert_first: bool = False) -> None:
        self.plan, self.root, self.expert_first = plan, root, expert_first
        self.results = Results(plan, root)

    def note(self, text: str) -> None:
        line = f"{datetime.now():%Y-%m-%d %H:%M:%S} {text}"
        print(line, flush=True)
        with (self.root / "evals" / "matrix.log").open("a") as f:
            f.write(line + "\n")

    def finish(self, cfg: TrainConfig) -> bool:
        """Train and evaluate one run. False if it keeps failing."""
        if self.results.complete(cfg.name):
            return True
        steps: list[tuple[str, Callable[[], bool]]] = [
            ("training", lambda: train_job(cfg, self.root)),
            (
                "evaluation",
                lambda: eval_job(
                    self.root / "runs" / cfg.name / f"step_{cfg.steps}.pt",
                    self.results.eval_dir(cfg.name),
                    euler_steps=self.plan.euler_steps,
                    episodes=self.plan.episodes_per_task,
                ),
            ),
        ]
        for what, job in steps:
            self.note(f"{cfg.name}: {what}")
            if not job():
                self.note(f"{cfg.name}: {what} FAILED, see evals/logs/{cfg.name}.*.log")
                return False
        self.note(f"{cfg.name}: done, {self.rates(cfg)}")
        return True

    def rates(self, cfg: TrainConfig) -> str:
        d = json.loads((self.results.eval_dir(cfg.name) / "success.json").read_text())
        return ", ".join(f"{e} {success_rate(tasks):.1f}%" for e, tasks in d.items())

    def block(self, runs: Sequence[TrainConfig]) -> bool:
        """Every run gets its turn even if an earlier one fails."""
        return all([self.finish(cfg) for cfg in runs])

    def run(self) -> int:
        if not self.block(self.plan.coupled_block()):
            self.note("the coupled block is incomplete: no H1 decision, stopping")
            return 1
        verdict, more = h1_decision(self.results)
        if more:
            self.note("H1: inconclusive, so five more seeds (01a §5)")
            self.save_verdict(verdict, more)
            if not self.block(self.plan.extended().coupled_block()):
                self.note("the extra seeds are incomplete: no H1 decision, stopping")
                return 1
            verdict, more = h1_decision(self.results)
        self.save_verdict(verdict, more)
        found = verdict["interference"]
        self.note(f"H1: interference in {', '.join(found) or 'neither body'}{'; safe' if verdict['safe'] else ''}")
        if not found:
            self.note("skipping the expert-first block (01a §5)")
        elif "first_look" in verdict and not self.expert_first:
            self.note("H1 needed the extra seeds: rerun with --expert-first for the expert-first block (01a §5)")
            found = []
        complete = self.block(self.plan.expert_first_block(found))
        complete &= self.block(self.plan.exploratory_block())
        (self.root / "evals" / "report.json").write_text(json.dumps(report(self.results), indent=1) + "\n")
        self.note("the matrix is finished" if complete else "the matrix is finished, with failed runs")
        return 0 if complete else 1

    def save_verdict(self, verdict: dict[str, Any], more: bool) -> None:
        out = {**verdict, "extra_seeds_pending": more}
        (self.root / "evals" / "h1.json").write_text(json.dumps(out, indent=1) + "\n")

    def status(self) -> str:
        decided = self.root / "evals" / "h1.json"
        verdict = json.loads(decided.read_text()) if decided.exists() else {"interference": []}
        extended = verdict.get("extra_seeds_pending") or "first_look" in verdict
        coupled = (self.plan.extended() if extended else self.plan).coupled_block()
        found = [] if extended and not self.expert_first else verdict["interference"]
        runs = [*coupled, *self.plan.expert_first_block(found), *self.plan.exploratory_block()]
        return "\n".join(f"{cfg.name:16} {self.state(cfg)}" for cfg in runs)

    def state(self, cfg: TrainConfig) -> str:
        if self.results.complete(cfg.name):
            return self.rates(cfg)
        run = self.root / "runs" / cfg.name
        if (run / f"step_{cfg.steps}.pt").exists():
            return "trained"
        if (run / "log.jsonl").exists():
            step = 0
            with contextlib.suppress(json.JSONDecodeError):  # a crash can cut the last line short
                for line in (run / "log.jsonl").read_text().splitlines():
                    step = json.loads(line)["step"]
            return f"training, step {step} of {cfg.steps}"
        return "waiting"


def _lock(root: Path) -> TextIO:
    lock = (root / "evals" / ".lock").open("w")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    return lock


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", type=Path, default=Path("configs/plan.json"))
    ap.add_argument("--root", type=Path, default=Path("."))
    ap.add_argument("--status", action="store_true", help="print where every run stands, and exit")
    ap.add_argument("--expert-first", action="store_true", help="run that block even if H1 needed the extra seeds")
    a = ap.parse_args(argv)
    matrix = Matrix(Plan.load(a.plan), a.root, a.expert_first)
    if a.status:
        print(matrix.status())
        return 0
    (a.root / "evals").mkdir(parents=True, exist_ok=True)
    with _lock(a.root):
        return matrix.run()


if __name__ == "__main__":
    raise SystemExit(main())
