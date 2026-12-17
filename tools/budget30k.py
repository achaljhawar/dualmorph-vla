"""Exploratory longer-budget block (not pre-registered; decided 2026-12-14 after H1).

The coupled block of the committed plan, but N = 30000 (+ 3000 cool-down) and seeds 0-2, run under a
separate root so no name collides with the matrix. Only the coupled block: no expert-first, no extra seeds.

  .venv/bin/python tools/budget30k.py [--root ~/dualmorph_budget30k]   (cwd: the repo; resumable)
Reads <root>/configs/plan_30k.json (copy configs/plan_30k.json there), writes <root>/evals/budget30k.json.
"""

import argparse
import json
from pathlib import Path

from dualmorph.analysis import Results, h1, h4
from dualmorph.matrix import Matrix, _lock
from dualmorph.plan import Plan

ap = argparse.ArgumentParser()
ap.add_argument("--root", type=Path, default=Path.home() / "dualmorph_budget30k")
ROOT = ap.parse_args().root
plan = Plan.load(ROOT / "configs" / "plan_30k.json")
(ROOT / "evals").mkdir(parents=True, exist_ok=True)
with _lock(ROOT):
    m = Matrix(plan, ROOT)
    m.note(f"budget block: {len(plan.coupled_block())} runs of {plan.total_steps} steps, seeds {list(plan.seeds)}")
    ok = m.block(plan.coupled_block())
    r = Results(plan, ROOT)
    out = {"exploratory": True, "plan": plan.model_dump(mode="json"), "h1": h1(r)}
    try:
        out["h4"] = h4(r)
    except Exception as e:  # descriptive extra; never lose the H1 table to it
        out["h4_error"] = repr(e)
    (ROOT / "evals" / "budget30k.json").write_text(json.dumps(out, indent=1, default=str) + "\n")
    m.note("budget block finished" if ok else "budget block finished, with failed runs")
