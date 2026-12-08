#!/usr/bin/env bash
# Parity hypothesis 1: LeRobot renders LIBERO at 360x360; both checkpoints were trained on 256x256
# dataset frames. Same eval as the Day-0 smoke run (79% at 360), only the render size changes.
set -u
export MUJOCO_GL=egl
B=.venv/bin
$B/lerobot-eval --policy.path=lerobot/smolvla_libero --env.type=libero --env.task=libero_spatial \
  --env.observation_height=256 --env.observation_width=256 \
  --eval.batch_size=5 --eval.n_episodes=10 \
  --rename_map="{\"observation.images.image\": \"observation.images.camera1\", \"observation.images.image2\": \"observation.images.camera2\"}" \
  --output_dir=reports/parity_spatial_lerobot_256 > reports/parity_spatial_lerobot_256.log 2>&1
echo "res256 exit $?"
