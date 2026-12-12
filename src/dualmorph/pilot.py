"""Phase P (01a §7): train the 30k pilot and turn it into the pre-registered plan.

python -m dualmorph.pilot [--root .]   -> configs/plan.json and evals/pilot.json; commit the first

Decides N (the run length), 4 vs 10 Euler steps, and e* (the body predicted to lose more). Resumable.
The pilot trains at a constant rate and keeps its full state at each checkpoint. A checkpoint k is
judged by its cool-down branch (round(COOLDOWN_FRAC x k) more steps, the rate falling to 0), which is
what a matrix run planned with N = k ends as; branches are trained only when a decision needs them.
The cheap open-loop pre-filter (`candidates`) reads the constant-rate checkpoints.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from dualmorph.analysis import gradient_norm_share, main_tasks, read_log, success_rate
from dualmorph.config import (
    COOLDOWN_FRAC,
    EVAL_EPISODES_PER_TASK,
    PILOT_CHECKPOINTS,
    Embodiment,
    TrainConfig,
    branch_config,
)
from dualmorph.jobs import eval_job, train_job
from dualmorph.plan import Plan
from dualmorph.rng import make_stream

Success = Mapping[Embodiment, Mapping[str, Sequence[bool]]]  # embodiment -> task -> episode outcomes
OpenLoop = Mapping[Embodiment, Mapping[str, float]]

CAP = 20_000
PLATEAU_POINTS = 3.0
SATURATED = 1.05  # 5k counts as converged open loop if its error is within 5% of the final one's
EULER_TOLERANCE = 0.01
EXPLORATORY_LIMIT = 15_000  # the budget rule: above it, the exploratory blocks go first


def success_interval(tasks: Mapping[str, Sequence[bool]], draws: int = 10_000) -> tuple[float, float]:
    """95% bootstrap interval of a checkpoint's success rate, in percent: episodes resampled within tasks."""
    rng = make_stream(0, "bootstrap").np
    per_task = [rng.binomial(len(x), np.mean(x), draws) for x in tasks.values()]  # resampling n booleans
    rates = 100 * np.sum(per_task, axis=0) / sum(len(x) for x in tasks.values())
    low, high = np.quantile(rates, [0.025, 0.975])
    return float(low), float(high)


def choose_steps(measure: Callable[[int], Success], candidates: Sequence[int], final: int) -> tuple[int, bool]:
    """(N, horizon_limited). N is the smallest candidate that reaches the 95% interval of the final
    checkpoint on both bodies. Success still rising by 3 points from 20k on: no plateau, so N is 20k and
    the runs are horizon-limited. measure is called only for the checkpoints the decision needs."""
    last, cap = measure(final), measure(CAP)
    if any(success_rate(last[e]) - success_rate(cap[e]) >= PLATEAU_POINTS for e in last):
        return CAP, True
    low = {e: success_interval(last[e])[0] for e in last}
    for k in sorted(c for c in candidates if c < CAP):
        at_k = measure(k)
        if all(success_rate(at_k[e]) >= low[e] for e in last):
            return k, False
    return CAP, False


def candidates(open_loop: Mapping[int, OpenLoop], final: int) -> list[int]:
    """The checkpoints worth rolling out: the earliest only if its open-loop error has already saturated."""
    first, *rest = sorted(k for k in open_loop if k != final)
    end = open_loop[final]
    if all(open_loop[first][e]["mean"] <= SATURATED * end[e]["mean"] for e in end):
        return [first, *rest]
    return rest


def same_open_loop(four: OpenLoop, ten: OpenLoop) -> bool:
    return all(abs(four[e]["mean"] / ten[e]["mean"] - 1) <= EULER_TOLERANCE for e in ten)


def same_success(four: Success, ten: Success) -> bool:
    """At most one episode apart, on each body."""

    def wins(s: Success, e: Embodiment) -> int:
        return sum(sum(x) for x in s[e].values())

    return all(abs(wins(four, e) - wins(ten, e)) <= 1 for e in ten)


def main_score(success: Success) -> Success:
    """Without the tasks that can be passed by chance (01a §6)."""
    return {e: main_tasks(t) for e, t in success.items()}


class Pilot:
    def __init__(self, root: Path, cfg: TrainConfig, episodes: int = EVAL_EPISODES_PER_TASK) -> None:
        self.root, self.cfg, self.episodes = root, cfg, episodes

    def cooled(self, step: int) -> TrainConfig:
        """The cool-down branch of checkpoint `step`, trained if it is not there yet."""
        cfg = branch_config(self.cfg, step, COOLDOWN_FRAC)
        if not (self.root / "runs" / cfg.name / f"step_{cfg.steps}.pt").exists():
            print(f"pilot: cool-down of step {step}", flush=True)
            state = self.root / "runs" / self.cfg.name / f"state_{step}.pt"
            if not train_job(cfg, self.root, branch_from=state):
                raise SystemExit(f"the cool-down of step {step} keeps failing: see evals/logs")
        return cfg

    def result(self, step: int, part: str, euler_steps: int = 10, cooled: bool = True) -> Any:
        """part of checkpoint `step`: of its cool-down branch, or (cooled=False) of the checkpoint itself."""
        cfg = self.cooled(step) if cooled else self.cfg
        last = cfg.steps if cooled else step
        out = self.root / "evals" / cfg.name / f"step_{last}_euler{euler_steps}"
        ckpt = self.root / "runs" / cfg.name / f"step_{last}.pt"
        if not (out / f"{part}.json").exists():
            print(f"pilot: {part} of {cfg.name} step {last} with {euler_steps} Euler steps", flush=True)
            if not eval_job(ckpt, out, euler_steps=euler_steps, episodes=self.episodes, only=part):
                raise SystemExit(f"evaluating step {step} keeps failing: see evals/logs")
        return json.loads((out / f"{part}.json").read_text())

    def decide(self) -> tuple[Plan, dict[str, Any]]:
        if not train_job(self.cfg, self.root):
            raise SystemExit("pilot training keeps failing: see evals/logs")
        final = self.cfg.steps
        ten: dict[int, OpenLoop] = {
            k: self.result(k, "open_loop", cooled=False) for k in (*self.cfg.checkpoints, final)
        }
        measured: dict[int, Success] = {}

        def measure(k: int) -> Success:
            measured[k] = main_score(self.result(k, "success"))
            return measured[k]

        steps, limited = choose_steps(measure, candidates(ten, final), final)
        # 4 Euler steps only if nothing changes. The rollouts cost an hour, so the cheap half goes first.
        four: OpenLoop = self.result(final, "open_loop", euler_steps=4)
        fast = same_open_loop(four, self.result(final, "open_loop")) and same_success(
            main_score(self.result(final, "success", euler_steps=4)), measure(final)
        )
        warmup = round(self.cfg.optim.warmup_frac * final)
        share = gradient_norm_share(read_log(self.root / "runs" / self.cfg.name), warmup)
        plan = Plan(
            steps=steps,
            euler_steps=4 if fast else 10,
            e_star=min(share, key=lambda e: share[e]),
            horizon_limited=limited,
            exploratory=steps <= EXPLORATORY_LIMIT,
            warmup_steps=warmup,
        )
        evidence = {
            "success": {k: {e: success_rate(t) for e, t in s.items()} for k, s in sorted(measured.items())},
            "final_interval": {e: success_interval(t) for e, t in measured[final].items()},
            "open_loop": ten,  # constant-rate checkpoints; success and the Euler check use cool-down branches
            "open_loop_euler4": four,
            "gradient_norm_share": share,
            "plan": plan.model_dump(mode="json"),
        }
        return plan, evidence


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path("."))
    ap.add_argument("--config", type=Path, default=Path("configs/pilot_cp_usep.yaml"))
    ap.add_argument("--plan", type=Path, default=Path("configs/plan.json"))
    a = ap.parse_args(argv)
    cfg = TrainConfig.from_yaml(a.config)
    if cfg.checkpoints != PILOT_CHECKPOINTS:
        raise SystemExit(f"{a.config}: checkpoints must be {PILOT_CHECKPOINTS}")
    if cfg.branch_points != (*PILOT_CHECKPOINTS, cfg.steps) or cfg.cooldown_steps:
        raise SystemExit(f"{a.config}: branch_points must be {(*PILOT_CHECKPOINTS, cfg.steps)}, with no cool-down")
    plan, evidence = Pilot(a.root, cfg).decide()
    (a.root / "evals" / "pilot.json").write_text(json.dumps(evidence, indent=1) + "\n")
    a.plan.write_text(plan.model_dump_json(indent=1) + "\n")
    print(json.dumps(evidence["plan"], indent=1))
    print(f"commit {a.plan}: that is the pre-registration")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
