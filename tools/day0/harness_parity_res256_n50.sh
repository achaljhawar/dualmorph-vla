#!/usr/bin/env bash
# Paired reference for reports/harness_parity_spatial50.jsonl: lerobot-eval on the same 50 init
# states per LIBERO-Spatial task, render 256 (the setting our evaluator uses).
set -u
export MUJOCO_GL=egl
B=.venv/bin
$B/lerobot-eval --policy.path=lerobot/smolvla_libero --env.type=libero --env.task=libero_spatial \
  --env.observation_height=256 --env.observation_width=256 \
  --eval.batch_size=5 --eval.n_episodes=50 \
  --rename_map="{\"observation.images.image\": \"observation.images.camera1\", \"observation.images.image2\": \"observation.images.camera2\"}" \
  --output_dir=reports/parity_spatial_lerobot_256_n50 > reports/parity_spatial_lerobot_256_n50.log 2>&1
echo "res256 n50 exit $?"
