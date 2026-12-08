#!/usr/bin/env bash
# The gate (01 §7.8): nothing launches on the Spark unless this exits 0.
set -euo pipefail
cd "$(dirname "$0")/.."
B=.venv/bin
step() { printf '\n== %s\n' "$*"; }

step ruff;              $B/ruff check .
                        $B/ruff format --check .
step pyright;           $B/pyright
step "semgrep rules";   $B/semgrep --test --quiet tools/semgrep
step semgrep;           $B/semgrep scan --config tools/semgrep --error --quiet --metrics=off \
                          --exclude 'tools/semgrep/*.py' src
step import-linter;     $B/lint-imports
step pytest;            $B/pytest -m "not slow" -x -q
step dry-run
for c in configs/*.yaml; do $B/python -m dualmorph.train "$c" --dry-run > /dev/null; done
$B/python -m dualmorph.train configs/pilot_cp_usep.yaml --dry-run \
  --pair configs/pilot_sf_cp.yaml configs/pilot_sa_cp.yaml > /dev/null
printf '\npreflight: PASS\n'
