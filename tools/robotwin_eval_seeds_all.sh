#!/usr/bin/env bash
# Freeze 50 expert-admitted eval seeds for every task in ROBOTWIN_TASKS (4 tasks in parallel).
set -u
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
. "$ROOT/tools/robotwin_env.sh"
cd "$ROOT/third_party/RoboTwin"
TASKS=$("$ROOT/.venv/bin/python" -c 'from dualmorph.config import ROBOTWIN_TASKS; print(" ".join(ROBOTWIN_TASKS))')
run() {
  local t=$1
  [ -f "$ROOT/reports/robotwin_eval_seeds/$t.json" ] && grep -q '"seed": 100' "$ROOT/reports/robotwin_eval_seeds/$t.json" \
    && [ "$("$ROOT/.venv/bin/python" -c "import json;print(len(json.load(open('$ROOT/reports/robotwin_eval_seeds/$t.json'))['admitted']))")" = 50 ] && return 0
  RT_DENOISER=optix "$ROOT/envs/robotwin/bin/python" -W ignore "$ROOT/tools/robotwin_eval_seeds.py" "$t" 50 \
    > "$ROOT/reports/robotwin_eval_seeds_$t.log" 2>&1
  echo "$t exit $?"
}
export -f run; export ROOT
printf '%s\n' $TASKS | xargs -P 4 -I{} bash -c 'run {}'
echo EVAL_SEEDS_DONE
