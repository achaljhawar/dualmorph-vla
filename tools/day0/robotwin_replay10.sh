#!/usr/bin/env bash
# Conversion-replay check (01 §7.5): replay recorded qpos for episodes 0-9 of every task in
# ROBOTWIN_TASKS through take_action on the Spark (OptiX). 4 tasks run in parallel.
# Output: reports/day0_robotwin_<task>_optix_replay10.json
set -u
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
. "$ROOT/tools/robotwin_env.sh"
cd "$ROOT/third_party/RoboTwin"
TASKS=$("$ROOT/.venv/bin/python" -c 'from dualmorph.config import ROBOTWIN_TASKS; print(" ".join(ROBOTWIN_TASKS))')
run() {
  local t=$1 out="$ROOT/reports/day0_robotwin_${t}_optix_replay10.json"
  [ -f "$out" ] && return 0
  RT_DENOISER=optix RT_TAG=replay10 "$ROOT/envs/robotwin/bin/python" -W ignore \
    "$ROOT/tools/day0/robotwin_checks.py" "$t" 0 1 2 3 4 5 6 7 8 9 > "$ROOT/reports/replay10_$t.log" 2>&1
  echo "$t exit $?"
}
export -f run; export ROOT
printf '%s\n' $TASKS | xargs -P 4 -I{} bash -c 'run {}'
echo REPLAY10_DONE
