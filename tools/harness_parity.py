"""Harness parity at full size (closes Day-0 issue #2): lerobot/smolvla_libero through our LIBERO evaluator,
LIBERO-Spatial, 50 initial states per task. Resumable: one JSON line per finished episode.

  MUJOCO_GL=egl .venv/bin/python tools/harness_parity.py [n_per_task=50]
Output: reports/harness_parity_spatial50.jsonl; summary printed at the end.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from dualmorph.eval.libero import rollout
from dualmorph.eval.reference import LeRobotSmolVLA

OUT = Path(__file__).resolve().parents[1] / "reports" / "harness_parity_spatial50.jsonl"

if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 50
    done = {(r["task_id"], r["init_state_id"]) for r in map(json.loads, OUT.open())} if OUT.exists() else set()
    policy = LeRobotSmolVLA()
    with OUT.open("a") as f:
        for task_id in range(10):
            for i in range(n):
                if (task_id, i) in done:
                    continue
                r = rollout(policy, "libero_spatial", task_id, init_state_id=i)
                f.write(
                    json.dumps({"task_id": task_id, "init_state_id": i, "success": r.success, "steps": len(r.actions)})
                    + "\n"
                )
                f.flush()
    rows = [json.loads(line) for line in OUT.open()]
    per_task = [sum(r["success"] for r in rows if r["task_id"] == t) for t in range(10)]
    print("per task", per_task, "total", sum(per_task), "/", len(rows), flush=True)
