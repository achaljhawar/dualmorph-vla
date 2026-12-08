#!/usr/bin/env bash
# Phase-0 harness-parity probe: libero_spatial task 5 (0/10 on Day 0), both public SmolVLA checkpoints.
set -u
export MUJOCO_GL=egl
B=.venv/bin
$B/lerobot-eval --policy.path=lerobot/smolvla_libero --env.type=libero --env.task=libero_spatial \
  --env.task_ids="[5]" --eval.batch_size=5 --eval.n_episodes=20 \
  --rename_map="{\"observation.images.image\": \"observation.images.camera1\", \"observation.images.image2\": \"observation.images.camera2\"}" \
  --output_dir=reports/parity_task5_lerobot > reports/parity_task5_lerobot.log 2>&1
echo "lerobot exit $?"
$B/lerobot-eval --policy.path=HuggingFaceVLA/smolvla_libero --env.type=libero --env.task=libero_spatial \
  --env.task_ids="[5]" --eval.batch_size=5 --eval.n_episodes=20 \
  --output_dir=reports/parity_task5_hfvla > reports/parity_task5_hfvla.log 2>&1
echo "hfvla exit $?"
echo PARITY_DONE
