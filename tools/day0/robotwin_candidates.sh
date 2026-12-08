#!/usr/bin/env bash
# Day-0: replacement candidates for stack_bowls_three (tied at distance 23 from 60% Pi0 Easy).
set -u
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"; cd "$ROOT"
for t in place_empty_cup dump_bin_bigbin; do
  .venv/bin/hf download TianxingChen/RoboTwin2.0 --repo-type dataset \
    --include "dataset/$t/aloha-agilex_clean_50.zip" --local-dir data/robotwin > /dev/null 2>&1
  mkdir -p data/robotwin/extracted/$t && unzip -q -o data/robotwin/dataset/$t/aloha-agilex_clean_50.zip -d data/robotwin/extracted/$t
  echo "$t data exit $? $(ls data/robotwin/extracted/$t/aloha-agilex_clean_50/data | wc -l) episodes"
done
. tools/robotwin_env.sh; cd third_party/RoboTwin
for t in place_empty_cup dump_bin_bigbin; do
  ../../envs/robotwin/bin/python -W ignore ../../tools/day0/robotwin_expert_rate.py $t 20 > /dev/null 2>&1; echo "$t expert exit $?"
  RT_DENOISER=optix ../../envs/robotwin/bin/python -W ignore ../../tools/day0/robotwin_checks.py $t 0 1 > /dev/null 2>&1; echo "$t replay exit $?"
done
echo CANDIDATES_DONE
