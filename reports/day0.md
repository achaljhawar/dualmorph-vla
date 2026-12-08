# Day-0 feasibility gate — DGX Spark (2026-12-08/09)

**Verdict: GO.** Both simulators run headless on aarch64 + GB10. Render parity holds after three
fixes now pinned in `src/dualmorph/config.py`. RoboTwin needed one task swap, recorded as a
pre-training amendment in 01a §3. LIBERO harness parity is explained, with one residual
checkpoint-specific gap noted below.

## Platform
| | |
| :-- | :-- |
| Hardware / OS | NVIDIA GB10 (sm_121), aarch64, Ubuntu 24.04.5, driver 580.178.04, CUDA 13.0 (V13.0.88), Vulkan 1.4.312 |
| Main env (`.venv`, py3.12) | torch 2.14.1+cu130, torchvision 0.29.1, lerobot 0.7.0, mujoco 3.8.1, robosuite 1.4.0, transformers 5.22.2, numpy 2.2.6 |
| RoboTwin env (`envs/robotwin`, py3.11) | torch 2.15.0, sapien 3.0.3, mplib 0.2.1 (aarch64 build, `patches/`), nvidia-curobo 0.7.8 (sm_120+PTX build), open3d 0.20.0, numpy 1.26.4. Full list: `envs/robotwin.lock.txt` |
| Setup | `third_party/README.md` (pins, patches, post-install edits) |

## LIBERO (`tools/day0/libero_checks.py` → `day0_libero.json`)
- **Control frequency:** one dataset frame is one 20 Hz env step, though `info.json` says `fps: 10`. Data/sim gain ratio is 0.87–1.08 over 8 episodes from all 4 suites; 10 Hz would give about 2. So H_franka = 16.
- **Orientation:** dataset images = sim render rotated 180°, RGB, for both cameras. Agentview MAE 7.2–8.7 for rot180 vs ≥ 17.7 for the next-best transform (Spatial, Goal, Long).
- **LIBERO-Object appearance gap:** same layout, but dataset frames are clearly brighter (floor and walls) than the eval render. MAE is about 40 and the transforms barely separate. Object is training data only; closed-loop success is measured on Long and Goal, whose renders match, so the gap never enters a success estimate. Recorded, not corrected.
- **Interface:** state 8D, action 7D. The gripper action is exactly ±1.
- MAEs are against `init_states[0]`, not each episode's own (unrecorded) initial state, so object positions differ. That is an upper bound on render error.

## LIBERO harness parity (SmolVLA through `lerobot-eval`, 10 episodes per task)
| Checkpoint | Suite | Render | Success | Per task |
| :-- | :-- | :-- | :-- | :-- |
| `lerobot/smolvla_libero` | Spatial | 360 (LeRobot default) | 79/100 | 9 9 9 9 7 **0** 9 9 8 10 |
| `lerobot/smolvla_libero` | Spatial | **256 (dataset size)** | **85/100** (94% excluding task 5) | 9 10 10 10 9 **0** 10 8 9 10 |
| `lerobot/smolvla_libero` | Object | 360 | 85/100 | 9 10 7 7 8 6 10 10 8 10 |
| `HuggingFaceVLA/smolvla_libero` (paper, VLM frozen) | Spatial | 360 | 69/100 | 7 9 9 6 7 5 7 7 7 5 |
| `HuggingFaceVLA/smolvla_libero` | Spatial | 256 | 72/100 | 5 8 9 6 9 3 7 9 9 7 |
| both checkpoints | Spatial task 5 only, 20 episodes | 360 | lerobot 2/20, paper 11/20 | |

- **Fix:** evaluators render at `EMBODIMENTS[e].image_hw` (256×256 for LIBERO). That recovers 6 points, and the lerobot checkpoint then reaches 94% on the 9 tasks other than task 5 (published Spatial is about 90%).
- **Task 5** ("pick up the black bowl on the ramekin…") fails for the lerobot checkpoint at both resolutions, while the paper checkpoint gets 11/20 on it. That points to the checkpoint, not the harness.
- **Paper checkpoint residual:** `HuggingFaceVLA/smolvla_libero` stays at 69–72 at both resolutions, so resolution is not its problem. It is a Sep-2025 checkpoint with an older config schema (`num_vlm_layers: 0`, `num_expert_layers: -1`, `SmolVLM2-500M-Instruct`, `n_action_steps: 1`) and may not load faithfully under lerobot 0.7.0. Not pursued further: the maintained checkpoint shows the harness works.
- **Status:** harness parity is established for the maintained checkpoint (94% on 9/10 Spatial tasks). Its own published per-suite number is not on its model card, so the 01 §7.4 check will use the 90% Spatial figure from the SmolVLA paper as the reference, with task 5 reported separately.
- `tests/test_eval_contracts.py` tracks our own evaluator's version of this (Phase 1).

## RoboTwin 2.0 (`tools/day0/robotwin_*.py`, survey `robotwin_survey.sh`)
Three fixes were needed before train and eval images match:
1. **JPEG codec.** All 16 tasks store legacy JPEGs (an RGB array passed to `cv2.imencode`). PIL decodes them with red and blue swapped: head MAE up to 31 vs about 1. Decode with `decode_image_bit` / `dualmorph.data.images.decode_frame`; tested against a real frame and the sim render.
2. **Denoiser.** SAPIEN's bundled OIDN 2.0.1 CUDA module has SASS for sm_70–90 only, with no PTX, so RoboTwin's `oidn` denoiser fails silently on GB10 and frames keep ray-tracing noise (head MAE about 4.4, wrists about 6.7). **OptiX** (from the driver) gives head ≤ 1.7 and wrists ≤ 4.1. Pinned as `ROBOTWIN_RT_DENOISER = "optix"`, with tolerances in `RENDER_PARITY_MAE`.
3. **Import order.** Importing `open3d` after `sapien` segfaults on aarch64; import `open3d` first.

Also verified:
- Action = qpos at t+1 (14D `joint_action/vector`).
- 3 cameras at 320×240. Data rate is 16.67 Hz (save_freq 15 at 250 Hz), so H_aloha = 13.
- `seed.txt` rebuilds each demo's scene exactly (initial-state error 0.0 on every episode tested).
- Replay costs 18–33 ms per action.
- cuRobo's core test suite passes on GB10: 29/29.

**Per-task feasibility** (expert = scripted expert on 20 consecutive seeds; x86 = `len(seed.txt)/(max seed+1)`; replay = recorded qpos replayed through `take_action`; MAE at frame 0 with OptiX):

| Task | Pi0 Easy | x86 expert | Spark expert | Ratio | Replay | Head MAE | Wrist MAE | Verdict |
| :-- | --: | --: | --: | --: | :-: | --: | --: | :-- |
| move_can_pot | 58 | 0.82 | 17/20 | 1.04 | 2/2 | 1.00 | 3.98 | keep |
| press_stapler | 62 | 0.98 | 19/20 | 0.97 | 2/2 | 0.69 | 3.44 | keep |
| click_alarmclock | 63 | 0.82 | 19/20 | 1.16 | 2/2 | 0.90 | 3.47 | keep |
| pick_dual_bottles | 57 | 0.98 | 17/20 | 0.87 | 2/2 | 1.11 | 4.11 | keep |
| put_bottles_dustbin | 54 | 0.62 | 12/20 | 0.97 | 2/2 | 1.69 | 3.97 | keep |
| move_playingcard_away | 53 | 1.00 | 20/20 | 1.00 | 2/2 | 0.79 | 3.46 | keep |
| put_object_cabinet | 68 | 0.12 | 13/20 | 5.4 | 2/2 | 1.27 | 3.64 | keep |
| rotate_qrcode | 68 | 0.83 | 18/20 | 1.08 | 2/2 | 0.81 | 3.46 | keep |
| handover_block | 45 | 0.88 | 19/20 | 1.08 | 2/2 | 0.99 | 3.87 | keep |
| click_bell | 44 | 1.00 | 20/20 | 1.00 | 2/2 | 0.64 | 3.45 | keep |
| beat_block_hammer | 43 | 0.74 | 18/20 | 1.22 | 1/2 (7/10 later) | 0.81 | 3.48 | keep (replay drift, expert fine) |
| stack_blocks_two | 42 | 1.00 | 19/20 | 0.95 | 2/2 | 0.85 | 3.62 | keep |
| place_can_basket | 41 | 0.74 | 15/20 | 1.01 | 2/2 | 1.57 | 3.87 | keep |
| open_microwave | 80 | 0.67 | 20/20 | 1.49 | 2/2 | 0.88 | 3.71 | keep |
| place_burger_fries | 80 | 1.00 | 20/20 | 1.00 | 2/2 | 1.13 | 3.55 | keep |
| **stack_bowls_three** | 66 | 0.66 | **2/20** | **0.15** | **0/2** | 1.09 | 3.65 | **drop**: cuRobo `IK_FAIL` after contact; frame 0 matches, so physics diverges |
| place_empty_cup (cand.) | 37 | 0.88 | 18/20 | 1.02 | 2/2 | 0.79 | 3.44 | **in** (replacement) |
| dump_bin_bigbin (cand.) | 83 | 8/20 on the same seeds | 4/20 | 0.50 | 2/2 | 0.93 | 3.44 | out (13/20 seeds unstable at setup) |

**Amendment (01a §3, before any training):** a task needs Spark/x86 expert ratio ≥ 0.75 and working
replay. `stack_bowls_three` → `place_empty_cup`. The tie at distance 23 was resolved by feasibility, so
the agreed tie-break (keep the set mean nearest 60%) was not needed. New set: 16 tasks, Pi0-Easy
mean 55.9%, 179,883 frames. Pinned as `ROBOTWIN_TASKS`.

## RoboTwin conversion replay, 10 episodes per task (2026-12-09, `tools/day0/robotwin_replay10.sh`)
Episodes 0–9 of each of the 16 tasks, recorded qpos replayed through `take_action` on the Spark with OptiX
(`reports/day0_robotwin_<task>_optix_replay10.json`).

- **Replay success: 152/160 (95%).** 14 tasks are at 9/10 or 10/10.
  - `beat_block_hammer` 7/10 (fails ep 0, 2, 7) and `place_can_basket` 7/10 (fails ep 5, 8, 9).
  - `put_bottles_dustbin` 9/10 (ep 7), `put_object_cabinet` 9/10 (ep 8).
- **Initial state:** error 0.0 on all 160 episodes, so divergence comes from contact physics during the rollout, not from scene setup.
- **Kept all 16.** Both 7/10 tasks have Spark expert ratios ≥ 1.0 (18/20 and 15/20), and eval seeds are expert-filtered on the Spark, so every eval episode is solvable under Spark physics. Open-loop drift caps how far x86 demos transfer as-is; it is identical across conditions. The x86 replay rate of the same demos is unknown, so 95% has no reference.
- **Render parity over 160 episodes:** head MAE median 0.87, max 1.70. Wrist median 3.48, p95 3.98, max 5.18. A few wrist frames (pick_dual_bottles, put_bottles_dustbin) exceed the 4.5 tolerance pinned from 2 episodes; the Phase-1 parity test must define its statistic (per-frame max vs. median) before it is written.
- The remaining wrist gap is handled by the pre-registered render-gap interaction check (01a §6) on replay-successful held-out episodes.

## Consequences for the plan
- Our evaluators: LIBERO renders at 256 and applies rot180. RoboTwin uses OptiX and the RoboTwin codec. Both run the frame-0 parity check (`tests/test_eval_contracts.py`).
- RoboTwin eval seeds are filtered by the scripted expert once on the Spark and frozen for all conditions (paired evaluation, 01 §7.7).
- RoboTwin episode lengths vary about 8× across tasks. Frame-uniform sampling within an embodiment weights long tasks more; this is identical across conditions and noted for the write-up.
