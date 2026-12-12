# Recipe diagnosis and one-at-a-time tests (2026-12-11/12)

**Verdict:** the first pilot's low ALOHA score came from two evaluator flaws and a training recipe
that underfit its own demos, not from the research question. The fixed recipe gets close to the
public SmolVLA checkpoints through the same evaluator on both robots. These five changes are made
for every condition alike, before any matrix run: 01a §3, "Recipe amendment (2026-12-12)".

## Setup
- Small diagnosis runs: CP specialist, seed 99 (the pilot's seed, used by no matrix run), 10k steps,
  1,500 warmup steps, batch 32.
  - ALOHA: 3 RoboTwin tasks (`move_can_pot`, `place_empty_cup`, `beat_block_hammer`).
  - Franka: 3 LIBERO tasks (`libero_goal` 6 and 9, `libero_10` 4).
- Closed loop: 30 episodes per task (90 per row), fixed camera (item 1), 10 Euler steps.
- Open loop: mean action error (ALOHA in radians) on the executed actions,
  for training demos ("trained") and held-out demos ("unseen").
- Scripts live outside the repo (`~/dm_diag` on the Spark). They patch the old code and gave
  the numbers below. The repo's implementation of the same changes is tested by `tests/` (see the end).

## Is the evaluator fair? Public checkpoints through our harness
| Checkpoint | Robot | Our evaluator |
| :-- | :-- | :-- |
| `lerobot/smolvla_robotwin` | ALOHA, 11 tasks | 192/330 |
| `lerobot/smolvla_robotwin` | ALOHA, 3 diagnosis tasks | 61/90 |
| `lerobot/smolvla_libero` | Franka, 3 diagnosis tasks | 59/90 |
| First pilot (old recipe, 30k) | ALOHA, 11 tasks | 13/330 |
| First pilot (old recipe, 30k) | Franka, 3 diagnosis tasks | 22/90 |

The harness scores public models well, so the fault was in our model.

## Evaluator flaws found
1. **Camera near plane.** SAPIEN 3.0.3 defaults to 0.1 m, which clipped the gripper out of both
   wrist views. At 0.01 m, wrist MAE against the dataset falls from 4.0 to 1.2 at frame 0, and from
   3.5–4.0 to 1.0–1.3 (per-task median) mid-episode. Locked in by
   `test_wrist_cameras_see_what_the_dataset_saw_mid_episode` (median < 2.5), and in the render-cache key.
2. **Normalization clip.** `[q01, q99] → [−1, 1]` with a clip changed real demo actions: replays of
   recorded actions succeed 102/110 raw, 86/110 clipped.

## Training recipe: underfit
Error on its own training demos (ALOHA, rad): old recipe 0.031–0.038; public model 0.008–0.014.
Franka first-move error: old pilot 0.090; public model 0.027.

| ALOHA run (3 tasks × 30) | Changes | Closed loop | Trained-demo error (first 13 actions) |
| :-- | :-- | :-- | :-- |
| Old recipe | none | 6/90 | 0.031–0.038 |
| 3 s plans only | 4 | 15/90 | — |
| Items 2–4, cosine decay | 2, 3, 4 | **50/90** | 0.008–0.013 |
| Items 2–4, cosine decay, executing the whole 50-step plan | 2, 3, 4 (no 0.8 s cut) | 27/90 | — |
| Items 2–4, constant rate, step 10k | 2, 3, 4 | 31/90 | 0.017–0.023 |
| Items 2–4, constant rate + 1k cool-down, step 11k | 2, 3, 4, 5 | **45/90** | 0.009–0.014 |
| Public `lerobot/smolvla_robotwin` | — | 61/90 | 0.008–0.014 |

| Franka run (3 tasks × 30) | Closed loop | First-move error, trained / unseen |
| :-- | :-- | :-- |
| Old pilot (30k) | 22/90 | 0.090 / — |
| Items 2–4, cosine decay, 60-step plans executing 16 | **56/90** | 0.023 / 0.057 |
| Public `lerobot/smolvla_libero` | 59/90 | 0.027 / — |

**Cool-down (item 5).** Judging a constant-rate checkpoint directly undersells it by 14 points
(31 vs 45/90). Its training-demo error roughly halves within 1k cool-down steps. This is why the pilot
judges every checkpoint *k* by its cool-down branch `k → 1.1 k`, which is the schedule of a matrix run
planned with *N = k*.

## One-at-a-time tests (each removes one change from the cosine 50/90 arm)
| Removed | Closed loop | Trained-demo error | Reading |
| :-- | :-- | :-- | :-- |
| none (reference) | 50/90 | 0.008–0.013 | — |
| Item 2: mean/std (back to clipped quantile scaling) | 40/90 | 0.012–0.018 | helps: −10 points, error up on all 3 tasks |
| Item 3: input-layer scale (back to std-0.02) | 43/90 | 0.008–0.015 | unclear: −7 points is within noise and the error barely moves; kept because it is SmolVLA's own init and costs nothing |
| Item 4: 3 s plans (back to 13-step plans) | 38/90 | 0.008–0.012 | helps: −12 points, though the shorter plan fits its demos as well; the gain is in closed loop |

Every removal costs points: 10 (scaling), 7 (init), 12 (plan length); the cool-down adds 14. With 90
episodes per arm, one difference alone is suggestive (a 10-point gap is about 1.4 standard errors).
Scaling and plan length are also backed by mechanism: the clip broke demo replays, and the open-loop
error says how well each arm fits. The init change is the weakest; it is kept because it is SmolVLA's
own initialization and costs nothing.

## Tests that pin the repo implementation
- `test_normalize.py`: mean/std, no clip, constant dimensions, refusal of barely-varying dimensions.
- `test_chunks.py`: hold-still padding past a demo's end, for both action kinds.
- `test_config.py`, `test_invariants.py`: horizons 50/13 and 60/16, `H_max = 60`, the cool-down shape,
  and branch configs.
- `test_train_smoke.py` (slow): a cool-down branch equals the run planned with it (relative weight
  difference ~1e-5, bf16), and a crash while saving a branch point does not lose it.
- `test_eval_contracts.py` (slow): wrist cameras mid-episode, OptiX render parity.
