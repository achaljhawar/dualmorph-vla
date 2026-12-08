"""Training entry point.  python -m dualmorph.train <config.yaml> [--dry-run] [--pair <specialist.yaml> ...]

Phase 0: --dry-run validates the config, the matched-design math and provenance. Model build and
the 3-step smoke run are added in Phase 2 (tests/test_invariants.py tracks that work).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

from dualmorph.config import EMBODIMENTS, H_MAX, TrainConfig, assert_matched_design

ROOT = Path(__file__).resolve().parents[2]


def _git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=False).stdout.strip()


def provenance(cfg: TrainConfig) -> dict[str, object]:
    lock = ROOT / "uv.lock"
    return {
        "git_sha": _git("rev-parse", "HEAD") or None,
        "dirty": bool(_git("status", "--porcelain", "--untracked-files=no")),
        "config_hash": cfg.config_hash(),
        "uv_lock_hash": hashlib.sha256(lock.read_bytes()).hexdigest()[:16] if lock.exists() else None,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--pair", nargs="*", default=[], help="specialist configs this unified run is compared with")
    a = ap.parse_args(argv)

    cfg = TrainConfig.from_yaml(a.config)
    for p in a.pair:
        assert_matched_design(cfg, TrainConfig.from_yaml(p))
    prov = provenance(cfg)
    report = {
        "name": cfg.name,
        "routing": cfg.routing,
        "topology": cfg.topology,
        "samples_per_embodiment": {e: cfg.samples_seen(e) for e in cfg.embodiments},
        "horizons": {e: EMBODIMENTS[e].horizon for e in cfg.embodiments},
        "h_max": H_MAX,
        "switch_step": cfg.switch_step if cfg.routing == "expert_first" else None,
        "paired_with": a.pair,
        **prov,
    }
    print(json.dumps(report, indent=2))
    if a.dry_run:
        return 0
    if prov["dirty"] or prov["git_sha"] is None:
        print("refusing to train: commit first (dirty tree or no commit)", file=sys.stderr)
        return 2
    raise NotImplementedError("training loop lands in Phase 2")


if __name__ == "__main__":
    sys.exit(main())
