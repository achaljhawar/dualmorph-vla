"""Collect everything the paper reports into paper/data/results.json, so figures and tables can be
rebuilt without the (gitignored) runs/ and evals/ trees.

    python paper/export.py [--plan configs/plan.json] [--root .] [--budget ~/dualmorph_budget30k]
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from dualmorph.analysis import (
    EQUIVALENCE_MARGIN,
    Results,
    gradient_norm_share,
    h1,
    h4,
    main_tasks,
    render_gap,
    success_rate,
)
from dualmorph.config import N_VLM_LAYERS
from dualmorph.plan import SPECIALIST, Plan

ARMS = {"sf": ("franka",), "sa": ("aloha",), "usep": ("franka", "aloha")}
BIN = 2000  # steps per bin for the descriptive H4 time course


def counts(tasks: dict[str, list[bool]]) -> dict[str, list[int]]:
    """task -> [successes, episodes], main tasks only."""
    return {t: [int(sum(x)), len(x)] for t, x in main_tasks(tasks).items()}


def vlm_clip_frac(log: list[dict[str, Any]]) -> float:
    """Step-weighted fraction of training steps where the VLM gradient norm exceeded clip_norm."""
    rows = [x for x in log if "clip_frac_vlm" in x]
    if not rows:
        return 0.0
    total_steps = 0
    clipped_steps = 0.0
    prev_step = -1
    for r in rows:
        w = r["step"] - prev_step
        clipped_steps += r["clip_frac_vlm"] * w
        total_steps += w
        prev_step = r["step"]
    return float(clipped_steps / total_steps)


def curves(log: list[dict[str, Any]], arm: str) -> dict[str, list[float]]:
    rows = [x for x in log if "loss" in x]
    out: dict[str, list[float]] = {"step": [x["step"] for x in rows]}
    for e in ARMS[arm]:
        out[f"loss_{e}"] = [x[f"loss_{e}"] for x in rows]
        out[f"grad_norm_expert_{e}"] = [x[f"grad_norm_expert_{e}"] for x in rows]
    out["grad_norm_vlm"] = [x["grad_norm_vlm"] for x in rows]
    return out


def h4_course(log: list[dict[str, Any]]) -> dict[str, list[float | None]]:
    """Network-level rho per BIN-step window: sums within the window first, then the ratio (01a §5 H4.3).
    Also the raw (not debiased) cosines, for scale: two batches of one body vs one batch of each."""
    rows = [x for x in log if "h4_cross" in x]
    out: dict[str, list[float | None]] = {"step": [], "rho": [], "raw_cross": [], "raw_franka": [], "raw_aloha": []}
    for lo in range(0, max(x["step"] for x in rows) + 1, BIN):
        w = [x for x in rows if lo <= x["step"] < lo + BIN]
        if not w:
            continue
        c = np.mean([np.sum(x["h4_cross"]) for x in w])
        f = np.mean([np.sum(x["h4_within_franka"]) for x in w])
        a = np.mean([np.sum(x["h4_within_aloha"]) for x in w])
        # h4_sqnorm_e: [batch 1, batch 2] x layer squared norms
        nf = np.mean([np.sum(x["h4_sqnorm_franka"], axis=1) for x in w], axis=0)
        na = np.mean([np.sum(x["h4_sqnorm_aloha"], axis=1) for x in w], axis=0)
        out["step"].append(lo + BIN / 2)
        out["rho"].append(float(c / math.sqrt(f * a)) if f > 0 and a > 0 else None)
        out["raw_cross"].append(float(c / math.sqrt(nf[0] * na[0])))
        out["raw_franka"].append(float(f / math.sqrt(nf[0] * nf[1])))
        out["raw_aloha"].append(float(a / math.sqrt(na[0] * na[1])))
    return out


def block(plan: Plan, root: Path, with_h4_extras: bool = True) -> dict[str, Any]:
    r = Results(plan, root)
    seeds = list(plan.seeds)
    runs: dict[str, Any] = {}
    for arm in ARMS:
        for k in seeds:
            name = plan.name("coupled", arm, k)
            d = r.eval_dir(name)
            success = json.loads((d / "success.json").read_text())
            log = r.log("coupled", arm, k)
            runs[name] = {
                "arm": arm,
                "seed": k,
                "success": {e: success_rate(t) for e, t in success.items()},
                "tasks": {e: counts(t) for e, t in success.items()},
                "open_loop": json.loads((d / "open_loop.json").read_text()),
                "vlm_clip_frac": vlm_clip_frac(log),
                "curves": curves(log, arm),
            }
    out: dict[str, Any] = {"plan": plan.model_dump(mode="json"), "runs": runs, "h1": h1(r)}
    out["h4"] = h4(r)
    if with_h4_extras:
        logs = {k: r.log("coupled", "usep", k) for k in seeds}
        out["h4_course"] = {k: h4_course(v) for k, v in logs.items()}
        out["gradient_norm_share"] = {k: gradient_norm_share(v, plan.warmup_steps) for k, v in logs.items()}
        # Per-layer debiased within-body alignment, for scale against the cross term.
        start = plan.warmup_steps
        out["h4_layer_sums"] = {
            k: {
                key: np.mean([x[f] for x in v if x["step"] >= start and "h4_cross" in x], axis=0).tolist()
                for key, f in (("cross", "h4_cross"), ("franka", "h4_within_franka"), ("aloha", "h4_within_aloha"))
            }
            for k, v in logs.items()
        }
        out["render_gap"] = render_gap(r, [], seeds)
    return out


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--plan", type=Path, default=Path("configs/plan.json"))
    p.add_argument("--root", type=Path, default=Path("."))
    p.add_argument("--budget", type=Path, default=None, help="root of the exploratory 30k block, if finished")
    p.add_argument("--out", type=Path, default=Path("paper/data/results.json"))
    a = p.parse_args(argv)

    plan = Plan.load(a.plan)
    out: dict[str, Any] = {
        "meta": {"n_vlm_layers": N_VLM_LAYERS, "equivalence_margin": EQUIVALENCE_MARGIN, "bodies": dict(SPECIALIST)},
        "matrix": block(plan, a.root),
        "pilot": json.loads((a.root / "evals" / "pilot.json").read_text()),
    }
    if a.budget is not None and (a.budget / "evals" / "budget30k.json").exists():
        out["budget30k"] = block(Plan.load(a.budget / "configs" / "plan_30k.json"), a.budget)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(out, indent=1, default=float) + "\n")
    print(f"wrote {a.out} ({a.out.stat().st_size // 1024} KB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
