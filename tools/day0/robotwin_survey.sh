#!/usr/bin/env bash
# Day-0 survey over the 16 pre-registered RoboTwin tasks: scripted-expert success rate on 20
# consecutive seeds + open-loop replay/render parity (OptiX) on 2 recorded episodes.
set -u
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
. "$ROOT/tools/robotwin_env.sh"
cd "$ROOT/third_party/RoboTwin"
PY="$ROOT/envs/robotwin/bin/python -W ignore"
for t in move_can_pot press_stapler click_alarmclock pick_dual_bottles put_bottles_dustbin stack_bowls_three \
         move_playingcard_away put_object_cabinet rotate_qrcode handover_block click_bell beat_block_hammer \
         stack_blocks_two place_can_basket open_microwave place_burger_fries; do
  [ -f "$ROOT/reports/day0_robotwin_expert_rate_$t.json" ] || $PY "$ROOT/tools/day0/robotwin_expert_rate.py" "$t" 20 > /dev/null 2>&1
  echo "$t expert exit $?"
  [ -f "$ROOT/reports/day0_robotwin_${t}_optix.json" ] || RT_DENOISER=optix $PY "$ROOT/tools/day0/robotwin_checks.py" "$t" 0 1 > /dev/null 2>&1
  echo "$t replay exit $?"
done
echo SURVEY_DONE
