# Do Two Bodies Fight Inside One Brain?

**A commit-locked, pre-specified test of cross-embodiment interference from coupled VLA training.**

Achal Jhawar · Independent researcher · December 2026

Paper source: [`paper/main.tex`](paper/main.tex) · Spec and hypotheses: [`docs/01a_research_question.md`](docs/01a_research_question.md) · License: [Apache-2.0](LICENSE)

---

Many vision-language-action (VLA) models attach a flow-matching action expert to a pretrained vision-language model (VLM). There are two ways to train this setup:

- **Coupled:** the action loss also trains the VLM.
- **Gradient-blocked:** the action loss does not reach the VLM. Some widely used models block these gradients, citing "presumably gradient interference".

Earlier work found that coupling helps a single robot. Prior work has not directly isolated what happens when **two very different robots** send gradients into the same VLM. This repository measures exactly that and nothing else.

**Result.** With SmolVLM2-500M, a single-arm Franka (LIBERO) and a bimanual ALOHA (RoboTwin 2.0), sharing a coupled VLM does not produce measurable interference above our 5-point non-inferiority margin:

- Both robots pass the pre-specified non-inferiority test at a −5-point margin (one-sided 97.2% lower bounds: +0.3 on Franka, −2.4 on ALOHA).
- The robots' VLM gradients are near-orthogonal on average across all 16 layers feeding the action expert (network-level debiased cosine ρ̂ = +0.003).
- The robot predicted in advance to lose (ALOHA) does lose, by about 1.0 point (95% CI [−2.5, +0.5]).

## Design

<p align="center"><img src="docs/figures/h1.png" width="560" alt="Paired effect of sharing the VLM, per body, with 95% CI and the 5-point non-inferiority margin"></p>

Every arm uses the same VLM. Each robot gets its own action expert (about 100M parameters, 16 layers, reading the VLM's key-value cache). As a result, **the VLM is the only trainable module the robots share** in the two-robot model. Each comparison is paired by seed:

| Arm | Trains on | VLM |
| :-- | :-- | :-- |
| `S_F`: Franka specialist | LIBERO (7-D single arm) | its own, coupled |
| `S_A`: ALOHA specialist | RoboTwin 2.0 (14-D bimanual) | its own, coupled |
| `U-sep`: unified, separate experts | both, 32 + 32 per batch | **shared**, coupled |

Within a seed, all three arms start from the same initialization and see each robot's data in the same order. The interference effect for robot *e* is

Δ_e = success(U-sep on *e*) − success(specialist on *e*),

computed per seed and then tested across seeds.

### Hypotheses (fixed before any training)

| | Claim | Test | Outcome |
| :-- | :-- | :-- | :-- |
| **H1** | Sharing the VLM hurts at least one robot | two-sided paired *t*, Holm-corrected; non-inferiority at −5 points (one-sided 97.2% bound) | No significant effect; both robots non-inferior |
| **H1-dir** | The robot with the smaller share of the VLM gradient loses more (predicted: ALOHA) | sign of Δ | Correct |
| **H4** | The robots' VLM gradients conflict | debiased cosine ρ̂ between per-robot gradients, one-sided | ρ̂ ≈ 0 at every layer; not confirmed |
| H2 | An expert-first schedule reduces interference | gated on H1 finding interference | Not run (gate closed) |

## Results

### Confirmatory matrix: 5 seed pairs, 20k steps (+2k cool-down)

| | Specialist | U-sep | Δ (unadjusted 95% CI) | Raw *p* | Holm *p* | One-sided 97.2% LB |
| :-- | --: | --: | :-- | --: | --: | --: |
| Franka (LIBERO-Goal + LIBERO-10, 600 episodes) | 49.1% | 51.6% | **+2.5** [+0.3, +4.8] | 0.036 | 0.073 | +0.3 |
| ALOHA (11 RoboTwin tasks, 330 episodes) | 17.8% | 16.8% | **−1.0** [−2.5, +0.5] | 0.145 | 0.145 | −2.4 |

<p align="center"><img src="docs/figures/h4.png" width="760" alt="Left: debiased Franka-vs-ALOHA gradient cosine per VLM layer, near zero everywhere. Right: within-robot gradient cosines stay positive over training while the cross-robot cosine stays at zero."></p>

- **Gradient alignment.** Mean debiased cross-robot cosine ρ̂ = +0.003, 95% CI [−0.011, +0.016], one-sided *p* = 0.68. Two mini-batches from the *same* robot stay aligned (Franka 0.07, ALOHA 0.17); Franka against ALOHA sits at 0.000.
- **Open-loop action error.** It does not change when the VLM is shared (paired differences under 0.001 in normalized units, *p* > 0.4).
- **Gradient share.** ALOHA contributes about 31% of the VLM gradient norm in U-sep.

### Exploratory block: 3 seed pairs, 30k steps (+3k cool-down)

The matrix was capped at a pre-specified step budget while success was still rising. This longer run was added after the main result and is **exploratory (not pre-specified)**.

| | Specialist | U-sep | Δ (95% CI) | Same seeds at 20k |
| :-- | --: | --: | :-- | --: |
| Franka | 59.3% | 59.2% | −0.1 [−1.4, +1.2] | +3.3 |
| ALOHA | 21.8% | 21.0% | −0.8 [−4.2, +2.6] | −1.3 |

With longer training both effects shrink toward zero, so the 20k Franka gain is consistent with faster early learning or sampling noise (Holm *p* = 0.073) rather than a lasting benefit. The gradients stay near-orthogonal (ρ̂ = +0.004).

### Limitations

- **Scale & domain separation.** One VLM size (500M) and one pair of robots with disjoint scenes, cameras and instructions, a frozen vision encoder and no vision-language co-training.
- **Horizon-limited.** The confirmatory result is at 20k steps.
- **Low ALOHA success.** About 18% at 20k steps (22% at 30k), so a 5-point margin is ~28% relative to ALOHA's baseline (the −2.4 lower bound is ~14% relative), and a floor effect could hide interference that only appears at higher performance.
- **No frozen-VLM control.** The frozen-VLM (`FZ`) and shared-expert (`U-shared`) blocks were dropped by the budget rule (`N > 15k`), so single-robot coupling gain over `FZ` at `lr_vlm = 1e-5` is assumed from prior work rather than re-measured here. VLM capability retention (POPE/GQA) and perturbed LIBERO (`LIBERO-Plus/PRO`) were also not measured.
- **Simulation only.**

## Commit-locked protocol trail

Decisions were committed to version control before the data they govern existed (self-hosted git commits rather than a third-party registry such as OSF). Times are AEDT.

| When | What | Commit |
| :-- | :-- | :-- |
| 9–11 Dec 2026 | Spec: hypotheses, tests, margin, seed count, task selection, evaluation budget, chance-task exclusion, second-look rule | `0798d55`, `cf2110f`, `583f82d`, `6732d5d`, `0200bd7` |
| 12 Dec, 18:09 (amended 18:30) | Recipe amendment after first pilot underfit (13/330 ALOHA), before final pilot and matrix | `0d57c18` |
| 13 Dec, 02:14 | Final pilot decisions committed: N = 20k, predicted loser e* = ALOHA ([`configs/plan.json`](configs/plan.json)) | `36979cc` |
| 13 Dec, 03:37 | First matrix run starts | |
| 14 Dec, 19:53 | Matrix finishes (about 40 h on one DGX Spark) | |
| 14 Dec, 21:20 | Exploratory 30k block starts, after the main result | |

*History note: before public release, repository history was rewritten via `git filter-repo` solely to drop non-experimental draft/planning notes and third-party patch lines; all training/evaluation/analysis code, protocol decisions and original commit timestamps are unchanged.*

## Reproducing

All runs used a single **NVIDIA DGX Spark** (GB10, aarch64, CUDA 13.0, 128 GB unified memory). Other CUDA machines should work for training. The RoboTwin simulator setup below is specific to aarch64.

### 1. Environments

```bash
uv sync                    # main env: Python 3.12, torch 2.14.1 (cu130), lerobot 0.7.0 (non-CUDA hosts: see §4)
```

The RoboTwin simulator runs in a second environment (`envs/robotwin`, Python 3.11). It needs a patched MPlib and cuRobo build. The full recipe, with pinned commits, is in [`third_party/README.md`](third_party/README.md). Source `tools/robotwin_env.sh` before using it.

### 2. Data

| Robot | Source | Location |
| :-- | :-- | :-- |
| Franka | HF `HuggingFaceVLA/libero` | `data/libero_hfvla` |
| ALOHA | HF `TianxingChen/RoboTwin2.0`, `aloha-agilex_clean_50` for the 16 pre-specified tasks | `data/robotwin/extracted` |

The vision encoder is frozen, so its features are computed once (and the held-out ALOHA episodes are re-rendered once for the render-gap check):

```bash
.venv/bin/python tools/build_feature_cache.py franka aloha
.venv/bin/python tools/build_spark_heldout_cache.py   # needs envs/robotwin
```

### 3. Check, pilot, matrix, analysis

```bash
tools/preflight.sh                       # ruff, pyright, semgrep, import-linter, fast tests, config dry-runs
.venv/bin/python -m dualmorph.pilot      # 30k pilot -> configs/plan.json (commit it to lock the plan)
.venv/bin/python -m dualmorph.matrix     # every planned run, train + evaluate; resumable
.venv/bin/python -m dualmorph.matrix --status
.venv/bin/python -m dualmorph.analysis   # -> evals/report.json (H1, H1-dir, H4)
```

Notes on the scripts above:

- **Clean tree.** A real training run refuses to start on a dirty git tree.
- **Restarting.** Rerun the same command after a crash: finished runs are skipped and interrupted ones resume.
- **Single run.** To train one config: `python -m dualmorph.train <config.yaml> [--dry-run] [--resume]`.

Exploratory 30k block:

```bash
mkdir -p ~/dualmorph_budget30k/configs && cp configs/plan_30k.json ~/dualmorph_budget30k/configs/
.venv/bin/python tools/budget30k.py      # -> ~/dualmorph_budget30k/evals/budget30k.json
```

### 4. Paper

All experimental results, tables and figures are generated from one JSON file (`paper/data/results.json`), so text, tables and figures stay in sync:

```bash
.venv/bin/python paper/export.py --budget ~/dualmorph_budget30k           # runs/ + evals/ -> paper/data/results.json
uv run --no-project --with matplotlib --with scipy --with numpy paper/figures.py  # -> paper/figures/*.pdf, docs/figures/*.png, paper/generated/*.tex
cd paper && tectonic -X compile main.tex
```

`paper/data/results.json` is committed. Without a DGX Spark (on any CPU machine, with no GPU, CUDA or runs needed), you can rebuild all figures, LaTeX macros/tables and the PDF using only the last two commands above. The fast unit/property test suite (`pytest -m "not slow"`) also runs on CPU without datasets or simulators (on macOS or non-CUDA hosts, install CPU PyTorch instead of the `pytorch-cu130` index pinned in `pyproject.toml`). Full training and closed-loop evaluation require a CUDA GPU, ~230 GB of storage, and the simulator environments in [`third_party/README.md`](third_party/README.md).

## Evaluation harness

Before any of our runs, both evaluators were checked by running public checkpoints through them:

| Public checkpoint | Benchmark | Success through our evaluator |
| :-- | :-- | :-- |
| `lerobot/smolvla_libero` | LIBERO-Spatial, 256 px (50 init states/task) | 399/500 (79.8%) *(vs. 406/500 = 81.2% via `lerobot-eval`)* |
| `lerobot/smolvla_robotwin` | the 11 evaluated RoboTwin tasks (30 ep/task) | 192/330 (58.2%) |

RoboTwin is rendered with the OptiX denoiser at 16 samples per pixel. A pre-specified render-gap check compares Spark renders with dataset frames; it found no significant interaction with condition (*p* = 0.17). Day-0 findings are in `reports/day0.md`.

## Repository layout

```
src/dualmorph/
  models/      VLM wrapper, action expert, flow matching, frozen vision features
  data/        episodes, chunking, normalization, stratified two-robot sampler, splits
  eval/        LIBERO and RoboTwin closed-loop evaluators, open-loop error, render gap
  train.py     one run (config -> runs/<name>)
  trainer.py   optimisation: parameter groups, LR schedule, routing, gradient diagnostics for H4
  optim.py     fused Triton AdamW: bf16 params, fp32 master weights, in-kernel clipping
  pilot.py     phase P: picks N, Euler steps and e*
  plan.py      the pre-specified matrix
  matrix.py    unattended train + evaluate of the whole plan
  analysis.py  H1, H1-dir, H4 and the descriptive checks
configs/       pilot configs, plan.json (commit-locked), plan_30k.json (exploratory)
docs/          canonical spec (01a_research_question.md) and README figures
paper/         LaTeX source, results export, figure and table generator
tools/         feature cache, RoboTwin sim server, harness parity, preflight, hooks
tests/         unit and property tests (the fast ones run in preflight)
patches/       aarch64 build patch for MPlib
```

`data/`, `runs/`, `evals/`, and the downloaded/built contents of `envs/` and `third_party/` are not tracked.

## Citation

```bibtex
@misc{jhawar2026twobodies,
  title  = {Do Two Bodies Fight Inside One Brain? A Pre-Specified, Commit-Locked Test of
            Cross-Embodiment Interference from Coupled {VLA} Training},
  author = {Jhawar, Achal},
  year   = {2026},
  howpublished = {\url{https://github.com/achaljhawar/dualmorph-vla}}
}
```

## License

Original code in this repository is licensed under the [Apache License 2.0](LICENSE). Third-party software and datasets have their own licenses; see [`third_party/README.md`](third_party/README.md) (in particular, cuRobo v0.7.8 is under NVIDIA's Non-Commercial License, for research and evaluation use only).

## Acknowledgements

This project builds on these works:

- **[LeRobot](https://github.com/huggingface/lerobot) and SmolVLA:** the policy code and the reference checkpoints.
- **[SmolVLM2](https://huggingface.co/HuggingFaceTB):** the VLM.
- **[LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO):** the Franka benchmark, used through the `HuggingFaceVLA/libero` dataset.
- **[RoboTwin 2.0](https://github.com/RoboTwin-Platform/RoboTwin):** the ALOHA benchmark, together with SAPIEN, MPlib and cuRobo.
