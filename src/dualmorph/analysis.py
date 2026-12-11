"""The pre-registered analysis (01a §5-§6). The seed is the unit of replication throughout.
python -m dualmorph.analysis [--plan configs/plan.json] [--root .]   -> evals/report.json
"""

from __future__ import annotations

import argparse
import json
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
from scipy import optimize, stats

from dualmorph.config import N_VLM_LAYERS, ROBOTWIN_CHANCE_TASKS, Embodiment, Routing
from dualmorph.plan import SPECIALIST, Arm, Plan

ALPHA = 0.05
EQUIVALENCE_MARGIN = 5.0  # points (01a §5 H1)
# H1 may be tested twice, at 5 seeds and again at 10. Simulated: these keep each false claim within 5%.
SECOND_LOOK_ALPHA = 0.04
SAFE_ALPHA = 0.028  # one-sided, at either look
Alternative = Literal["two-sided", "greater", "less"]
Tasks = Mapping[str, Sequence[bool]]  # task -> success of its episodes
Score = Callable[[Tasks], float]


# --- tests --------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class TTest:
    n: int
    mean: float
    sd: float
    p: float
    low: float  # 95% confidence limits, two-sided whatever the test
    high: float


def t_test(d: Sequence[float], alternative: Alternative = "two-sided") -> TTest:
    """One-sample t-test of mean 0, over per-seed values."""
    x = np.asarray(d, dtype=np.float64)
    n, mean, sd = len(x), float(x.mean()), float(x.std(ddof=1))
    if sd == 0:  # scipy gives nan
        hit = {"two-sided": mean != 0, "greater": mean > 0, "less": mean < 0}[alternative]
        return TTest(n, mean, sd, 0.0 if hit else 1.0, mean, mean)
    r: Any = stats.ttest_1samp(x, 0.0, alternative=alternative)
    half = float(stats.t.ppf(0.975, n - 1)) * sd / math.sqrt(n)
    return TTest(n, mean, sd, float(r.pvalue), mean - half, mean + half)


def holm[K](p: Mapping[K, float]) -> dict[K, float]:
    """Holm-Bonferroni adjusted p-values."""
    out: dict[K, float] = {}
    running = 0.0
    for rank, k in enumerate(sorted(p, key=lambda k: p[k])):
        running = max(running, min(1.0, (len(p) - rank) * p[k]))
        out[k] = running
    return out


def lower_bound(d: Sequence[float], alpha: float = SAFE_ALPHA) -> float:
    """The one-sided lower confidence bound of the mean."""
    x = np.asarray(d, dtype=np.float64)
    return float(x.mean() - stats.t.ppf(1 - alpha, len(x) - 1) * x.std(ddof=1) / math.sqrt(len(x)))


def detectable_effect(sd: float, n: int, alpha: float = ALPHA / 2, power: float = 0.8) -> float:
    """The smallest mean a two-sided t-test at alpha finds with this power (default alpha: the stricter
    Holm step over two embodiments)."""
    # T = (Z + d sqrt n) / S with S^2 ~ chi2 / df, averaged over S: scipy's noncentral t returns nan here.
    s = np.sqrt(stats.chi2.ppf((np.arange(4000) + 0.5) / 4000, n - 1) / (n - 1))
    reach = float(stats.t.ppf(1 - alpha / 2, n - 1)) * s

    def missing(d: float) -> float:
        nc = d * math.sqrt(n)
        return float(np.mean(stats.norm.cdf(nc - reach) + stats.norm.cdf(-nc - reach))) - power

    high = 1.0
    while missing(high) < 0:
        high *= 2
    root: Any = optimize.brentq(missing, 0.0, high)
    return sd * float(root)


# --- results on disk ----------------------------------------------------------------------------------


class Results:
    """Reads what the runs and evaluations of a plan left under root."""

    def __init__(self, plan: Plan, root: Path) -> None:
        self.plan, self.root = plan, root

    def eval_dir(self, name: str) -> Path:
        return self.root / "evals" / name / f"step_{self.plan.steps}"

    def complete(self, name: str) -> bool:
        return all((self.eval_dir(name) / f).exists() for f in ("success.json", "open_loop.json"))

    def success(self, routing: Routing, arm: Arm, seed: int, e: Embodiment, score: Score | None = None) -> float:
        """The main score, in percent, unless another is asked for."""
        f = self.eval_dir(self.plan.name(routing, arm, seed)) / "success.json"
        return (score or success_rate)(json.loads(f.read_text())[e])

    def open_loop(self, routing: Routing, arm: Arm, seed: int, e: Embodiment) -> dict[str, float]:
        f = self.eval_dir(self.plan.name(routing, arm, seed)) / "open_loop.json"
        return json.loads(f.read_text())[e]

    def log(self, routing: Routing, arm: Arm, seed: int) -> list[dict[str, Any]]:
        return read_log(self.root / "runs" / self.plan.name(routing, arm, seed))

    def has(self, routing: Routing, arm: Arm, seed: int) -> bool:
        return self.complete(self.plan.name(routing, arm, seed))


def main_tasks(tasks: Tasks) -> Tasks:
    return {t: x for t, x in tasks.items() if t not in ROBOTWIN_CHANCE_TASKS}


def success_rate(tasks: Tasks) -> float:
    """The main score: every episode counts once, but for the tasks that can be passed by chance."""
    return success_rate_all_tasks(main_tasks(tasks))


def success_rate_all_tasks(tasks: Tasks) -> float:
    return 100 * float(np.mean([x for episodes in tasks.values() for x in episodes]))


def read_log(run_dir: Path) -> list[dict[str, Any]]:
    """The metric records of a run, without its provenance lines."""
    records = [json.loads(line) for line in (run_dir / "log.jsonl").read_text().splitlines()]
    return [r for r in records if "git_sha" not in r]


# --- hypotheses ---------------------------------------------------------------------------------------


def vlm_effect(r: Results, routing: Routing, e: Embodiment, score: Score | None = None) -> list[float]:
    """T_VLM(routing, e) of each seed pair: U-sep minus e's specialist, in points."""
    return [
        r.success(routing, "usep", k, e, score) - r.success(routing, SPECIALIST[e], k, e, score) for k in r.plan.seeds
    ]


def h1(r: Results, alpha: float = ALPHA) -> dict[str, Any]:
    """Does coupling make the bodies interfere inside the VLM? Needs the CP block."""
    effect: dict[Embodiment, list[float]] = {e: vlm_effect(r, "coupled", e) for e in SPECIALIST}
    tests = {e: t_test(d) for e, d in effect.items()}
    p = holm({e: t.p for e, t in tests.items()})
    out: dict[str, Any] = {
        e: {
            "per_seed": effect[e],
            **asdict(tests[e]),
            "p_holm": p[e],
            "interference": p[e] < alpha and tests[e].mean < 0,
            "lower_bound": lower_bound(effect[e]),
            "mde": detectable_effect(tests[e].sd, tests[e].n, alpha / 2) if tests[e].sd > 0 else 0.0,
        }
        for e in effect
    }
    worse = min(tests, key=lambda e: tests[e].mean)
    return {
        "seeds": list(r.plan.seeds),
        "effect": out,
        "interference": [e for e in effect if out[e]["interference"]],
        "safe": all(out[e]["lower_bound"] > -EQUIVALENCE_MARGIN for e in effect),
        "direction": {"predicted": r.plan.e_star, "observed": worse, "correct": worse == r.plan.e_star},
    }


def inconclusive(verdict: Mapping[str, Any]) -> bool:
    """Neither interference nor safe: what the extra seeds are for (01a §5)."""
    return not verdict["interference"] and not verdict["safe"]


def h1_decision(r: Results) -> tuple[dict[str, Any], bool]:
    """(H1's verdict so far, whether it is inconclusive and the extra seeds' runs are still to be made)."""
    verdict = h1(r)
    if not inconclusive(verdict) or not r.plan.extra_seeds:
        return verdict, False
    more = Results(r.plan.extended(), r.root)
    if not all(more.complete(c.name) for c in more.plan.coupled_block()):
        return verdict, True
    return {**h1(more, SECOND_LOOK_ALPHA), "first_look": verdict}, False


def h2(r: Results, interference: Sequence[Embodiment]) -> dict[str, Any]:
    """Does expert-first warmup reduce the interference? Only where H1 found some. Needs their EF runs."""
    out: dict[str, Any] = {}
    for e in interference:
        ef, cp = vlm_effect(r, "expert_first", e), vlm_effect(r, "coupled", e)
        gap = t_test([a - b for a, b in zip(ef, cp, strict=True)], "greater")
        unified = t_test(
            [r.success("expert_first", "usep", k, e) - r.success("coupled", "usep", k, e) for k in r.plan.seeds],
            "greater",
        )
        out[e] = {"gap": asdict(gap), "unified": asdict(unified), "p": max(gap.p, unified.p)}
    adjusted = holm({e: out[e]["p"] for e in out})
    gaps = holm({e: out[e]["gap"]["p"] for e in out})
    for e in out:
        out[e]["p_holm"] = adjusted[e]
        if adjusted[e] < ALPHA:
            out[e]["verdict"] = "mitigation"
        else:  # a smaller gap without a better unified model is a worse specialist
            out[e]["verdict"] = "under-adaptation" if gaps[e] < ALPHA else "inconclusive"
    return out


def gradient_sums(log: Sequence[Mapping[str, Any]], start: int) -> dict[str, np.ndarray]:
    """Per VLM layer, the means over logged steps >= start of the three H4 inner products."""
    rows = [x for x in log if x["step"] >= start and "h4_cross" in x]
    if not rows:
        raise ValueError(f"no H4 records from step {start} on")
    keys = {"cross": "h4_cross", "franka": "h4_within_franka", "aloha": "h4_within_aloha"}
    return {k: np.mean([x[name] for x in rows], axis=0) for k, name in keys.items()}


def conflict(sums: Mapping[str, np.ndarray], layers: slice) -> float | None:
    """rho over a set of layers: sums first, then the ratio. None if a denominator is not positive."""
    c, f, a = (float(sums[k][layers].sum()) for k in ("cross", "franka", "aloha"))
    return c / math.sqrt(f * a) if f > 0 and a > 0 else None


def h4(r: Results) -> dict[str, Any]:
    """Do the two bodies' gradients conflict in the VLM? Over the CP U-sep runs."""
    half = N_VLM_LAYERS // 2
    sums = {k: gradient_sums(r.log("coupled", "usep", k), r.plan.warmup_steps) for k in r.plan.seeds}
    rho = {k: conflict(s, slice(None)) for k, s in sums.items()}
    contrast: dict[int, float | None] = {}
    for k, s in sums.items():
        low, up = conflict(s, slice(half)), conflict(s, slice(half, None))
        contrast[k] = up - low if up is not None and low is not None else None

    def test(values: Mapping[int, float | None]) -> dict[str, Any]:
        kept = [v for v in values.values() if v is not None]
        t = asdict(t_test(kept, "less")) if len(kept) > 1 else None
        return {"per_seed": dict(values), "gated_out": [k for k, v in values.items() if v is None], "test": t}

    network, layers = test(rho), test(contrast)
    network["confirmed"] = network["test"] is not None and network["test"]["p"] < ALPHA
    negative = sum(float(s["cross"].sum()) < 0 for s in sums.values())
    network["sign_test_p"] = float(stats.binomtest(negative, len(sums), 0.5, alternative="greater").pvalue)
    # Fixed-sequence gatekeeping: the layer contrast counts only once the network-level test rejects.
    layers["tested"] = network["confirmed"]
    layers["confirmed"] = network["confirmed"] and layers["test"] is not None and layers["test"]["p"] < ALPHA
    per_layer = {k: [conflict(s, slice(i, i + 1)) for i in range(N_VLM_LAYERS)] for k, s in sums.items()}
    return {"network": network, "layers": layers, "per_layer_descriptive": per_layer}


def gradient_norm_share(log: Sequence[Mapping[str, Any]], start: int) -> dict[Embodiment, float]:
    """Each body's share of the VLM gradient norm, over logged steps >= start (01a §5 H1-dir)."""
    rows = [x for x in log if x["step"] >= start and "h4_cross" in x]
    if not rows:
        raise ValueError(f"no H4 records from step {start} on")
    norm: dict[Embodiment, float] = {
        e: math.sqrt(np.mean([np.mean(x[f"h4_sqnorm_{e}"], axis=0).sum() for x in rows])) for e in SPECIALIST
    }
    return {e: v / sum(norm.values()) for e, v in norm.items()}


def render_gap(r: Results, interference: Sequence[Embodiment], h1_seeds: Sequence[int]) -> dict[str, Any]:
    """Does the dataset-vs-Spark render gap bias the ALOHA contrasts? A significant test downgrades the
    matching claim to "conditional on the render gap" (01a §6)."""

    def gap(routing: Routing, arm: Arm, k: int) -> float:
        return r.open_loop(routing, arm, k, "aloha")["render_gap"]

    def excess(routing: Routing, seeds: Sequence[int] = r.plan.seeds) -> list[float]:
        return [gap(routing, "usep", k) - gap(routing, "sa", k) for k in seeds]

    tests = {"h1": t_test(excess("coupled", h1_seeds))}
    if "aloha" in interference:
        tests["h2_gap"] = t_test([a - b for a, b in zip(excess("expert_first"), excess("coupled"), strict=True)])
        tests["h2_unified"] = t_test([gap("expert_first", "usep", k) - gap("coupled", "usep", k) for k in r.plan.seeds])
    return {k: {**asdict(t), "caveat": t.p < ALPHA} for k, t in tests.items()}


def exploratory(r: Results) -> dict[str, Any]:
    """Labelled exploratory in the write-up (01a §5); differences in points, no tests."""
    shared = [k for k in r.plan.seeds[:3] if r.has("coupled", "ushared", k)]
    frozen = [k for k in r.plan.seeds[:1] if all(r.has("frozen", arm, k) for arm in SPECIALIST.values())]
    return {
        "shared_expert_minus_separate": {
            e: [r.success("coupled", "ushared", k, e) - r.success("coupled", "usep", k, e) for k in shared]
            for e in SPECIALIST
        },
        "coupled_minus_frozen_specialist": {
            e: [r.success("coupled", a, k, e) - r.success("frozen", a, k, e) for k in frozen]
            for e, a in SPECIALIST.items()
        },
    }


def success_table(r: Results, score: Score = success_rate) -> dict[str, dict[str, float]]:
    names = sorted(p.name for p in (r.root / "evals").iterdir() if r.complete(p.name))
    return {
        n: {e: score(t) for e, t in json.loads((r.eval_dir(n) / "success.json").read_text()).items()} for n in names
    }


def code_versions(r: Results) -> dict[str, list[str]]:
    """git commit -> the finished runs trained at it. More than one is worth explaining."""
    out: dict[str, list[str]] = {}
    for n in success_table(r):
        for line in (r.root / "runs" / n / "log.jsonl").read_text().splitlines():
            if sha := json.loads(line).get("git_sha"):
                runs = out.setdefault(sha, [])
                if n not in runs:
                    runs.append(n)
    return out


def report(r: Results) -> dict[str, Any]:
    confirmatory, pending = h1_decision(r)
    last = Results(r.plan.extended(), r.root) if "first_look" in confirmatory else r
    found: list[Embodiment] = confirmatory["interference"]
    ready = all(r.complete(c.name) for c in r.plan.expert_first_block(found))
    tested: list[Embodiment] = found if ready else []
    return {
        "plan": r.plan.model_dump(mode="json"),
        "success": success_table(r),
        "success_all_tasks": success_table(r, success_rate_all_tasks),
        "h1": confirmatory,
        "h1_extra_seeds_pending": pending,
        "h1_all_tasks_descriptive": asdict(t_test(vlm_effect(last, "coupled", "aloha", success_rate_all_tasks))),
        "h2": h2(r, tested) if found and ready else None,
        "h4": h4(r),  # on the first five seeds whatever H1 needed, so that its sample size is fixed
        "h4_all_seeds_descriptive": h4(last) if last is not r else None,
        "render_gap": render_gap(r, tested, last.plan.seeds),
        "exploratory": exploratory(r),
        "code_versions": code_versions(r),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", type=Path, default=Path("configs/plan.json"))
    ap.add_argument("--root", type=Path, default=Path("."))
    a = ap.parse_args(argv)
    out = json.dumps(report(Results(Plan.load(a.plan), a.root)), indent=1)
    (a.root / "evals" / "report.json").write_text(out + "\n")
    print(out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
