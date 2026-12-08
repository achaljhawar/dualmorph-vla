#!/usr/bin/env bash
# Phase-0 harness parity: paper checkpoint on full libero_spatial (published 90%), then the
# lerobot checkpoint on libero_object (tests the Day-0 brightness gap between dataset and sim).
set -u
export MUJOCO_GL=egl
B=.venv/bin
$B/lerobot-eval --policy.path=HuggingFaceVLA/smolvla_libero --env.type=libero --env.task=libero_spatial \
  --eval.batch_size=5 --eval.n_episodes=10 --output_dir=reports/parity_spatial_hfvla > reports/parity_spatial_hfvla.log 2>&1
echo "spatial_hfvla exit $?"
$B/lerobot-eval --policy.path=lerobot/smolvla_libero --env.type=libero --env.task=libero_object \
  --eval.batch_size=5 --eval.n_episodes=10 \
  --rename_map="{\"observation.images.image\": \"observation.images.camera1\", \"observation.images.image2\": \"observation.images.camera2\"}" \
  --output_dir=reports/parity_object_lerobot > reports/parity_object_lerobot.log 2>&1
echo "object_lerobot exit $?"
echo PARITY_FULL_DONE
