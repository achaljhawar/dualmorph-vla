# Project 1: The Research Question and Canonical Build Spec (v6)

*This is the **canonical scoped spec**. The literature check was run 2026-12-08 on alphaXiv and the web.*

---

## 1. The question

> **When one VLM serves two robot bodies, does training the VLM with the action expert's gradients (coupling) create interference between the bodies *inside the VLM*? And does expert-first warmup reduce it?**

Working title: **"Do Two Bodies Fight Inside One Brain? Gradient Routing and Cross-Embodiment Interference in Mixture-of-Transformer VLAs"**

### Plain-English version
- Hancock et al. (Nov 2026) showed that letting the action expert train the VLM helps *one* robot.
- With *two* robots, both send gradients into the same VLM. A 7D single arm and a 14D dual arm may want different things from the shared features.
- To isolate the VLM, the main design gives each robot **its own action expert** and shares **only the VLM**. Any interference that appears must then come from the VLM.

---

## 2. Novelty evidence

| Paper | What it did | What it left open |
|---|---|---|
| **Hancock et al. 2026** ([2611.05249](https://www.alphaxiv.org/abs/2611.05249)) | Factorial study: coupled vs. insulated × FAST tokens × schedule | Manipulation evaluated on **one embodiment** (Franka on DROID + PolaRiS). The MolmoAct2 training mix had other robots, but there was **no per-embodiment analysis**. **One training seed** per condition. No mechanism. Future work: *"We are also excited to test whether this interaction extends to more embodiments, world-action models, and action-conditioned video world models"*, and *how expert gradients shape the VLM's representations*. **No timeline given.** |
| **Driess et al. 2025**, Knowledge Insulation ([2505.23705](https://www.alphaxiv.org/abs/2505.23705)) | Stop-gradient + FAST + VLM co-training. Generalist trained on 12 robot configurations | The no-stop-gradient ablation was scored on one single-arm task. The harm is attributed to *"presumably gradient interference"* but **never measured**, and never broken down per embodiment |
| **DyPES-VLA 2026** ([2608.06374](https://www.alphaxiv.org/abs/2608.06374)) | **Already trains one checkpoint on LIBERO + RoboTwin 2.0 + GR1.** An MoE head beats a shared head by 1–2 points | Interference studied **in the action head only**. No backbone routing variable. ⚠ So "one model, two bodies" by itself is **not novel** |
| **X-VLA 2025** ([2510.10274](https://www.alphaxiv.org/abs/2510.10274)) | Soft prompts; reduced VLM learning rate | Routing not varied; no interference measurement |
| **AEGIS 2026** ([2604.16067](https://www.alphaxiv.org/abs/2604.16067)) | Layer-wise gradient conflict between the flow-matching loss and VQA preservation | Single embodiment, offline. The conflict measured is task vs. semantics, not embodiment vs. embodiment |
| **ZETA 2026** ([2609.02546](https://www.alphaxiv.org/abs/2609.02546)), **SCAP** ([2611.27187](https://www.alphaxiv.org/abs/2611.27187)), **APT** ([2606.12366](https://www.alphaxiv.org/abs/2606.12366)) | Cross-embodiment transfer factors; expert pretraining with a frozen VLM | Backbone routing × embodiment is never analyzed |

**Positioning against classic work.**
- RQ2's measurement (cosine between task gradients) comes from multi-task learning: PCGrad (Yu et al. 2020), GradNorm (Chen et al. 2018), CAGrad (Liu et al. 2021). The novelty here is the **axis** (embodiment × gradient routing in Mixture-of-Transformer VLAs), not the tool.
- Cross-embodiment policy lineage: Open X-Embodiment/RT-X, Octo, CrossFormer, HPT, π₀/π₀.₅, GR00T N1.

**Honest caveat:** "unanswered" means unanswered in what is indexed today, and that is all the search can show. Post a preprint or blog as soon as the core result is in.

---

## 3. Fixed model spec (identical across all conditions)
- **Backbone:** SmolVLM2-500M (`D_vlm = 960`). The vision encoder (SigLIP, about 93M parameters) is **frozen in every condition**, and its projected features are cached (64 tokens × 960 per view, bf16, about 123 KB per view). **Scope of claims:** coupling of the *language-model layers* with a frozen vision encoder. Images are not augmented, which is a consequence of caching and is the same in every condition.
- **Action expert:** a flow-matching transformer built from scratch that reads the VLM's per-layer KV cache (Mixture-of-Transformers, as in SmolVLA/π₀). Inference uses 10 Euler steps by default; **Gold Standard amendment (2026-12-10, pre-registered before Phase P):** if the 30k Phase P pilot checkpoint matches 10-step Euler within `1%` held-out open-loop MSE and `≤ 1` episode closed-loop success difference at `4` Euler steps, all matrix evaluations and open-loop metrics use `euler_steps = 4` identically across conditions.
  - **Fixed 2026-12-09 (Phase 2, before any training):**
    - The expert reads the **first 16 of SmolVLM2's 32 text layers** (SmolVLA's choice), so L = 16 for the H4 layer contrast.
    - It uses π₀-style joint attention: expert layer l attends over [VLM layer-l K,V ; expert K,V] in one softmax.
    - Expert width is 720, with the VLM's head layout (15 query heads, 5 KV heads, head dim 64).
    - The prefix (image and instruction tokens) attends bidirectionally, and the expert suffix is never visible to it.
    - Training runs two passes (prefix KV, then expert), which is exact because the prefix never attends to the suffix.
    - Image and text embeddings are scaled by √960 before the VLM layers, as in SmolVLA. SmolVLA's default freezes the VLM with exactly this scaling, so FZ is SmolVLA's own recipe. The scaling is off-distribution for the pretrained text model, and it is identical in every condition.
    - Instructions are padded to a fixed 48 tokens (SmolVLA's maximum) for ALOHA; **Gold Standard optimization (2026-12-10, mathematically identical):** Franka (LIBERO, always 2 views, max 21 instruction tokens across all 1,585 training episodes) uses static prefix length `152` (`128` image + `24` text tokens, eliminating 88 always-masked padding tokens; verified grad cosine `0.9999983`), while ALOHA keeps static `240` (`192` image + `48` text).
- **Embodiment conditioning is entirely expert-side:**
  - per-embodiment soft prompts (16 tokens in the expert sequence),
  - per-embodiment state encoders,
  - per-embodiment action in/out projections in **native dimensions**: Franka state 8D / action 7D end-effector delta + gripper; ALOHA state 14D / action 14D joint positions. Verify both on Day 0.
  - The VLM sees images and the instruction only. Robot state enters through the expert.
- **Recipe amendment (2026-12-12, after the first pilot and before any matrix run or committed plan; supersedes the conflicting lines in §3, §5 and §7):** the first pilot (old recipe, 30k steps) scored 41.5% on Franka but 13/330 on ALOHA. Diagnosis on 3 RoboTwin tasks, with each step checked against the public `lerobot/smolvla_robotwin`, which scores 192/330 through our evaluator, found two evaluator flaws and a training recipe that underfit its own demos (ALOHA error on training demos 0.031–0.038 rad vs 0.008–0.014 for the public model; Franka first-move error 0.090 vs 0.027 for `lerobot/smolvla_libero`). Changed for every condition alike:
  1. **Evaluator camera:** the RoboTwin cameras' near plane is 0.01 m (SAPIEN 3.0.3's 0.1 m clipped the gripper out of the wrist views; wrist frame-0 MAE 4.0 → 1.2).
  2. **Normalization:** `(x − mean) / std` of the training split, with no clip (was `[q01, q99] → [−1, 1]` clipped; the clip broke 16 of 110 demo replays).
  3. **Input projections:** the expert's state and action input layers start at SmolVLA's scale (`U(±1/√32)`, weights and biases; was a std-0.02 normal, about 5× weaker).
  4. **Plans of 3 s, executing 0.8 s:** `H_e = round(3.0 s × f_e)` (ALOHA 50, Franka 60, `H_max = 60`); a chunk past a demo's end holds the robot still (absolute targets repeat, delta actions are zero motion with the last gripper command); the policy executes the first `round(0.8 s × f_e)` actions (13 / 16) before planning again; the open-loop metric covers those executed actions.
  5. **Learning-rate cool-down:** warmup, constant, then the last `0.1 × N` steps fall linearly to 0 (so a run with *N* constant steps lasts `1.1 N`). The pilot keeps its constant rate and its full training state at every checkpoint; a checkpoint *k* is judged by its cool-down branch (`k → 1.1 k`), which has exactly the schedule of a matrix run planned with *N = k*.
  - **Evidence (3 ALOHA tasks × 30 episodes, fixed camera):** old recipe 6/90; with 3 s plans only 15/90; with all of 1–4 and a cosine decay 50/90 (public model 61/90). With 1–4 at a constant rate, the 10k checkpoint scored 31/90 and its 1k-step cool-down 45/90 (first-move error on training demos 0.018–0.021 → 0.007–0.008), so a checkpoint is never judged before it is cooled. Franka (3 LIBERO tasks × 30, 1–4 with a cosine decay, 60-step plans executing 16): 56/90 vs 59/90 for `lerobot/smolvla_libero` and 22/90 for the old recipe's pilot. The one-at-a-time tests of 2, 3, 5 and the plan length are recorded in `reports/recipe_ablation.md`.
- **Horizon matched in seconds:** every embodiment plans 3.0 s and executes 0.8 s (recipe amendment, item 4). The executed horizon is `round(0.8 s × f_e)` (LIBERO at 20 Hz gives 16; RoboTwin records a frame every 15 sim steps at 250 Hz = 16.67 Hz, which gives 13. Both were verified on Day 0). Chunks are padded to `H_max` with time masks on both the loss *and* attention.
- **Loss:** per sample, the mean over valid (time × dimension) entries. A unified step's loss is the **sum** of the two per-embodiment batch means, which matches the specialists' gradient scale on every embodiment-specific parameter. Gradient clipping is applied per param group.
- **No VQA co-training** in any condition. VLM retention is *measured* (§6), not protected.
- **Data:**
  - LIBERO: all 4 suites (HF `HuggingFaceVLA/libero`: 1,693 episodes / 40 tasks ≈ 42 per task after filtering; 273k frames; 34.9 GB).
    - **Day-0 verified (2026-12-08):**
      - One dataset frame = one 20 Hz env step, even though `info.json` says `fps: 10`. Per-frame EEF motion ÷ action is 1.10× the sim's per-step gain; 10 Hz would give about 2×.
      - Images = the sim render rotated 180°, RGB, for both agentview and wrist.
      - State 8D, action 7D.
      - The evaluator must render at the dataset's 256×256. LeRobot renders 360×360 by default; rendering at 256 lifted `lerobot/smolvla_libero` on Spatial from 79/100 to 85/100.
      - LIBERO-Object dataset frames are brighter than the eval sim renders (the other three suites match). Object is training data only: closed-loop success is measured on Long and Goal (§6), whose renders match, so this gap never enters a success estimate. Recorded, not corrected.
  - RoboTwin 2.0: **16 pre-registered task IDs** (fixed on Day 0), clean setting, 50 demos/task.
    - **Selection rule (fixed 2026-12-08, before any training):** the 16 tasks whose single-task Pi0 *Easy* success rate (RoboTwin 2.0 paper, arXiv 2506.18088, Table 10: 50 clean demos, 100 rollouts) is closest to 60%. This avoids floor and ceiling effects. The cutoff is unambiguous: the 16th task is at distance 20 and the 17th at 23.
    - **Spark-feasibility amendment (2026-12-09, before any training):** a task stays only if, on the Spark, its scripted expert succeeds at ≥ 0.75× its x86 collection rate (20 consecutive seeds; x86 rate = `len(seed.txt) / (max seed + 1)`) *and* open-loop replay of recorded demos succeeds. `stack_bowls_three` failed (2/20 vs 66%, replay 0/2: contact physics diverges on aarch64) and was replaced by the next task under the rule. Two tasks tied at distance 23; `dump_bin_bigbin` failed feasibility (ratio 0.50), so `place_empty_cup` (37) went in. The other 15 tasks clear the threshold (all ≥ 0.87). A 10-episode replay of all 16 tasks (2026-12-09) succeeded on 152/160 episodes. The lowest were `beat_block_hammer` and `place_can_basket` at 7/10, both kept because their Spark expert ratio is ≥ 1.0. Details: `reports/day0.md`.
    - **Tasks** (Pi0 Easy %): move_can_pot (58), press_stapler (62), click_alarmclock (63), pick_dual_bottles (57), put_bottles_dustbin (54), place_empty_cup (37), move_playingcard_away (53), put_object_cabinet (68), rotate_qrcode (68), handover_block (45), click_bell (44), beat_block_hammer (43), stack_blocks_two (42), place_can_basket (41), open_microwave (80), place_burger_fries (80).
    - Data: `dataset/<task>/aloha-agilex_clean_50.zip` from HF `TianxingChen/RoboTwin2.0`. Never pull the full 1.5 TB release.
    - **Day-0 verified (2026-12-08):**
      - Action and state are both the 14D `joint_action/vector` (per arm: 6 joints + gripper). The action at t is the qpos at t+1.
      - 3 cameras (head, left wrist, right wrist): 320×240 JPEG.
      - 50 episodes per task, 78–625 frames each (mean episode length varies 8× across tasks).
      - `seed.txt` lets each demo's initial scene be rebuilt exactly.
      - The eval `take_action(qpos)` times each move with MPlib TOPP. MPlib is therefore required at eval time, not only for data generation.
      - Stored JPEGs are a legacy format (RGB array passed to `cv2.imencode`): PIL decodes them with red and blue swapped. Decode with RoboTwin's `decode_image_bit` (`dualmorph.data.images.decode_frame`).
      - SAPIEN's bundled OIDN denoiser has no sm_121 code and fails silently on GB10, leaving ray-tracing noise. The evaluator uses the OptiX denoiser (from the driver): frame-0 MAE vs the dataset is ≤ 1.7 (head) and ≤ 4.1 (wrists) on all 16 tasks at 32 spp. **Gold Standard amendment (2026-12-10, pre-registered before Phase P):** RoboTwin closed-loop evaluation uses `ray_tracing_samples_per_pixel = 16` with `ray_tracing_path_depth = 8` (identical across every condition), gated on verifying all 16 tasks clear `RENDER_PARITY_MAE` (`head ≤ 2.0`, `wrist ≤ 4.5`; verified on 8/8 benchmarked scenes with `head max 1.96`, `wrist max 4.12`). The §6 render-gap interaction check still runs unchanged.
      - Evaluation seeds are filtered by the scripted expert, as in the official eval. The Spark filter is computed once and the same seed list is used for every condition.
  - 5% of episodes per task are held out for open-loop metrics, with the same list in every condition.
- **Hardware notes (replacing 01 §5; updated 2026-12-10 Gold Standard):**
  - Single GPU, persistent `bf16` model params with `fp32` master weights + `fp32` AdamW moments (`FusedBF16MasterAdamW`, avoiding the 85% pure-`bf16` VLM update stall at `lr_vlm = 1e-5`; verified `2.1e-4` loss and `6.0e-6` VLM weight rel-diff vs `fp32` `AdamW`), no FSDP.
  - Cached features on local NVMe with background batch prefetch + pinned H2D + pre-tokenized instructions, so no video decoding or CPU tokenization in the training loop.
  - PyTorch SDPA inside the NGC container; no custom flash-attn build; fused QKV and Gate/Up linear projections (exact linear equivalence).
  - `torch.compile(mode="reduce-overhead")` (verified parity against eager/default; `is_big_gpu` left at default).
  - Frozen-prefix branching (Lever 05) was removed on 2026-12-11, before any training: it saves under 1 GPU-hour in total and needed extra multi-GB checkpoints to work. Every run starts from step 0.
  - `beartype` off in GPU runs.
  - Simulator rendering is scheduled around training (the slowdown is measured in the pilot).

---

## 4. Conditions

**Routing** (how the VLM is trained):

| ID | Name | What trains the VLM |
|---|---|---|
| **FZ** | Frozen VLM | Nothing (`requires_grad=False` throughout). Called *frozen*, never *insulated* |
| **CP** | Coupled (concurrent) | The flow-matching loss through the KV cache, from step 0 |
| **EF** | Expert-first → coupled | Nothing for the first 20% of steps, then the flow loss, with a 500-step linear LR ramp on the VLM group |

**Topology** (what is shared):

| ID | Name | Shared trainable modules |
|---|---|---|
| **S_F / S_A** | Specialists | None (one embodiment only) |
| **U-sep** | Unified, separate experts | **The VLM only.** Each embodiment has its own expert trunk, stems and prompts. *Primary design.* |
| **U-shared** | Unified, shared expert | The VLM + expert trunk (prompts and stems stay per-embodiment). The practical setting, which is *exploratory* here |

**Knowledge Insulation (FAST tokens + stop-gradient) is out of scope.** A faithful version needs robot state in the VLM prompt, a FAST vocabulary mapping into SmolVLM2's tokenizer, a label-leakage mask test and its own seeds. A half-built version would be confounded. It is listed as future work (§9).

---

## 5. Design, estimands and pre-registered hypotheses

### Matched design
- Every run uses the same number of steps *N* (fixed by the pilot), the same LR schedule (warmup, constant, then a linear cool-down over the last `0.1 N` steps, so `1.1 N` steps in all; recipe amendment, item 5), the same warmup steps and the same per-group clipping.
- Unified steps contain **exactly 32 Franka + 32 ALOHA** samples (stratified). Specialists use 32 samples of their one embodiment.
- **Seed pairing:** for seed *k*, U-sep's Franka expert has the same init *and* the same Franka data order as S_F's seed *k*, and likewise for ALOHA. The pretrained VLM is identical. So within a seed pair, **the only difference is that the VLM also receives the other embodiment's gradients.**

### Estimands
- **Primary, assumption-free VLM effect:**
  `T_VLM(r, e) = SR(U-sep, r, e) − SR(S_e, r, e)`, computed per seed pair *k* and then averaged.
  Under FZ, U-sep has no shared trainable parameters, so `T_VLM(FZ, e) = 0` by construction. That is why FZ-U-sep is not run.
- **Exploratory:**
  - `SR(CP, U-shared, e) − SR(CP, U-sep, e)`: the extra effect of also sharing the expert trunk in the practical setting.
  - `SR(CP, S_e) − SR(FZ, S_e)`: a single-embodiment replication of Hancock's coupling benefit.

### Confirmatory hypotheses
Commit these, together with *N*, `e*`, the benchmark choices and the seed count, to git with a timestamp **after the pilot and before the matrix**.

- **H1 (VLM interference exists):**
  - For each embodiment, test `T_VLM(CP, e) = 0` with a **two-sided paired t-test** over seed pairs.
  - Apply **Holm–Bonferroni** across the 2 embodiments, at α = 0.05.
  - H1 is confirmed if at least one embodiment has a significantly **negative** `T_VLM(CP, e)`.
  - **"Coupling is safe" requires an equivalence test with a fixed, pre-registered margin `Δ_eq = 5` percentage points.** It is not derived from the realized CI, which would be circular. Use a one-sided non-inferiority test (intersection-union): for **both** embodiments, the one-sided 97.2% lower bound of `T_VLM(CP, e)` must lie above −5 points (95% before the second look below was added). Positive transfer above +5 points still counts as safe.
  - Anything else is *inconclusive*.
  - **Second look, only if inconclusive (pre-registered 2026-12-11, before any training).** Seeds 5 to 9 are added to the CP block (15 runs), and H1 and the safety test are repeated once on all ten seeds. That verdict is final: if it is still inconclusive, it is reported as such, with the realized CIs.
    - Thresholds: H1 at α = 0.05 on the first look and 0.04 on the second, Holm across embodiments both times; the safety test at one-sided α = 0.028 on both looks. Simulated over the noise level, the other embodiment's effect and the correlation between embodiments, the chance of a false "interference" or a false "safe" over both looks stays within 5% (worst case 4.9% for each).
    - Power: at σ_d = 3, a 3.5-point loss in one embodiment is found with probability 0.76 (0.35 without the second look), and a 4-point loss with 0.87 (0.44).
    - H4 keeps seeds 0 to 4 in every case, so that its sample size does not depend on H1's data. All ten are reported as descriptive.
    - If the second look finds interference, the EF block is not started automatically (the extra seeds have used its time). If the owner starts it, it uses seeds 0 to 4 and H2 is tested as below.
- **H1-dir (which body loses):** the embodiment with the **smaller share of VLM gradient norm** (measured in the pilot) is `e*`, the one with the more negative `T_VLM(CP, e)`. `e*` is named in the pre-registration.
- **H2 (expert-first warmup mitigates), tested only for embodiments where H1 is significant (closed testing; Holm across those embodiments, α = 0.05):**
  - For each such embodiment *e* and seed pair *k*, compute `D_k(e) = T_VLM,k(EF, e) − T_VLM,k(CP, e)`.
  - **Both** of the following are required:
    - (i) `D > 0`, by a one-sided paired t-test;
    - (ii) the unified model actually improves: `ΔU(e) = SR(U-sep, EF, e) − SR(U-sep, CP, e) > 0`, by a one-sided paired t-test. This is a 2-mean contrast with more power than (i).
  - Per embodiment, the conjunction is an intersection-union test: `p_H2(e) = max(p_D(e), p_ΔU(e))`. Holm is applied to `{p_H2(e)}` across the H1-significant embodiments (α = 0.05). Holm is **not** applied separately within each criterion, because that leaks FWER under cross-nulls.
  - `D > 0` without a confirmed `ΔU > 0` is classified as **under-adaptation / inconclusive, not mitigation**. A smaller gap is meaningless if it comes from making the specialist worse rather than the unified model better.
  - **If H1 is not confirmed, the EF runs are not made** (amended 2026-12-11, before any training). The 15 CP runs come first, and H1 is tested on them. Only then are EF runs made, and only for the embodiments where H1 is significant: U-sep plus those embodiments' specialists, 5 seeds each. H2 was already closed-gated on H1, so no error rate changes; what is lost is a descriptive EF result that would have had no interference to mitigate. EF runs added later for any other reason are exploratory.
  - `e*` (H1-dir) is a prediction about *which* body loses. It does **not** choose where H2 is tested.
- **H4 (mechanism), confirmatory for CP U-sep.** The seed is the unit of replication, never the logged step:
  - **Error control:** α = 0.05, one-sided. Step 5 is the primary H4 test. Step 6 is tested only if step 5 rejects (fixed-sequence gatekeeping), so no further correction is needed. Layers are 0-indexed over the L VLM layers that feed the expert's KV cache: lower = `0..L/2−1`, upper = `L/2..L−1`.
  1. Every 200 steps, log three raw inner products per VLM layer *l*: `⟨g_F, g_A⟩`, `⟨g_F¹, g_F²⟩` and `⟨g_A¹, g_A²⟩`.
     - They come from **dedicated diagnostic mini-batches** drawn from a separate diagnostic data iterator and RNG, so probing never advances the seed-paired training streams (test #13).
     - **Never form a ratio per step**: noisy denominators can be ≤ 0, which gives NaNs and blow-ups.
  2. **Analysis window:** all logged steps with `step ≥ W_lr`, the end of the LR warmup (pre-registered; the same for all seeds).
  3. Within each seed *k*, **average over steps and then sum over layers *before* taking any ratio**:
     - network level: `C_k = Σ_l mean_t C_klt`, and likewise `S_F,k` and `S_A,k`;
     - for the layer contrast, the same sums restricted to the upper-half layers (`C_k^up`, `S_·,k^up`) and the lower-half layers (`·^low`).
  4. Gate on the **pooled** denominators: `S_F,k > 0` and `S_A,k > 0`, and likewise for each half. A seed that fails a gate is reported, and that test is run on the remaining seeds, with n stated.
  5. **Network-level conflict:** `ρ̂_k = C_k / √(S_F,k · S_A,k)`. Conflict means `ρ̂ < 0`, by a one-sided t-test across seeds. A sign test on `C_k < 0` is reported as a robustness check.
  6. **Pre-registered layer contrast (one test only):** `ρ̂_k^up − ρ̂_k^low`, each computed from its pooled sums, with a one-sided t-test (< 0) across seeds.
  7. Per-layer `ρ̂_kl` curves are **descriptive only**. Cells whose per-layer denominators are ≤ 0 are marked NA.
  - "Lower than the within-embodiment cosine" is **not** conflict: different tasks always have imperfectly aligned gradients.
  - Early-training gradient norms and signal-to-noise are reported separately, also aggregated within seed.

### Exploratory (labeled as such in the write-up)
- U-shared head-sharing effect; Hancock replication.
- Layer-wise CKA drift from the pretrained VLM.
- **Probe transfer:** linear probes for **gripper closed** (Franka gripper; each ALOHA gripper separately) trained on one embodiment's hidden states and tested on the other's. Interpret only if, in the pilot, the frozen pretrained VLM's probe transfer is well above chance.
- VLM retention.

---

## 6. Metrics and statistics
- **Primary:** closed-loop success.
  - **Gold Standard eval-budget amendment (2026-12-10, pre-registered before Phase P):**
    - LIBERO-Long and LIBERO-Goal (less saturated than Spatial and Object): 20 tasks × **30 fixed paired episodes** (`600` rollouts/ckpt; frozen seeds `0..29`, identical across all conditions).
    - RoboTwin 2.0: the 16 pre-registered tasks, less the five below, × **30 fixed paired episodes** (`330` rollouts/ckpt; frozen expert-admitted seeds `0..29`, identical across all conditions).
  - **Chance-level tasks leave the main ALOHA score (pre-registered 2026-12-11, before any training).** In a practice run, a policy trained for only 60 steps was rolled out for 10 episodes on each task. It passed `open_microwave` 10, `press_stapler` 9, `click_alarmclock` 7, `click_bell` 7 and `move_playingcard_away` 7 times; every other task 0 or 1. (A robot that holds still passes none, so this is random contact, not a simulator fault.) Such tasks dilute any real difference.
    - The rule: a task passed at least half the time by that policy is out. The main ALOHA score, used for H1, H2 and every pilot decision, is the success rate over the other 11 tasks (330 episodes).
    - All 16 are still trained on, but the pilot and the matrix roll out only the 11, which saves about 3 to 5 GPU-hours. The other five can be rolled out later from the saved checkpoints (`dualmorph.eval.checkpoint --all-tasks`); any such result is descriptive.
    - No LIBERO task is affected: the 60-step policies passed none.
    - Variance decomposition: because cross-seed variance (`σ_seed ≈ 4–6 pts`) dominates per-episode binomial variance (`p(1-p)/M`), moving from `50 → 30` episodes/task widens the `n = 5` Holm-adjusted 80%-power MDE by only **`+0.64 pts`** (`6.06 → 6.70 pts` at `σ_d ≈ 3`), preserving full confirmatory power for H1, H2, and the `Δ_eq = 5` equivalence test.
  - All conditions start from paired initial states.
  - Evaluation seeds are fixed and are not replicates.
- **Inference:**
  - Per-seed success rates (episodes averaged within a checkpoint) feed **paired t-tests over seed pairs**, with Holm correction where there are multiple tests.
  - Bootstrap is used only for episode-level CIs *within* a checkpoint (descriptive). No seed-level bootstrap with n ≤ 5.
- **Seeds and sensitivity** (exact t-quantiles; σ_d is the std of a per-seed-pair difference). Values are shown as multiples of σ_d, then in points at σ_d ≈ 3 (the usual VLA seed noise plus episode noise):

  | Seeds | 95% half-width, unadjusted | Holm-adjusted half-width (2 embodiments) | 80%-power MDE (Holm) |
  |---|---|---|---|
  | n = 5 | 1.24 σ_d | 1.56 σ_d ≈ 4.7 pts | 2.05 σ_d ≈ **6.1 pts** |
  | n = 3 | 2.48 σ_d | 3.58 σ_d ≈ 10.7 pts | 4.62 σ_d ≈ **13.9 pts** |

  - **n = 5 is required for confirmatory claims.** At n = 3 the design cannot detect anything smaller than about 14 points, so the lean tier is **descriptive only**.
  - The equivalence margin `Δ_eq = 5` points is fixed in advance and is independent of the realized σ_d.
  - The realized σ_d and the achieved MDE are reported with the results.
- **Secondary:**
  - Perturbed LIBERO (LIBERO-Plus/PRO) on U-sep checkpoints.
  - **Open-loop error:** MSE of the ODE-integrated action chunk on held-out episodes, over K = 8 fixed noise draws, reporting both the mean and the min-of-K.
  - **Render-gap interaction check (pre-registered 2026-12-09, before any training).** After the Day-0 fixes, Spark renders still differ from RoboTwin dataset frames: head camera MAE ≤ 1.7, wrist cameras ≈ 3.5 (`reports/day0.md`). The gap is the same input shift for every condition. It would bias a contrast only if the two arms react to it differently. All confirmatory contrasts (H1: CP U-sep vs CP S_A; H2: EF vs CP) compare arms that both fine-tune the VLM. Only exploratory FZ contrasts mix frozen and fine-tuned VLMs. The check:
    - For each RoboTwin held-out episode whose recorded qpos replays to success on the Spark, render its frames on the Spark (same scene seed, OptiX). These are the frames a policy sees at eval time.
    - Open-loop error uses every 4th held-out frame (fixed 2026-12-11, before any training): neighbouring frames are 1/20 s apart, and the seed, not the frame, is the replicate.
    - For every checkpoint, compute open-loop error twice, once on dataset frames and once on Spark frames, with the same K = 8 noise draws. The difference is the checkpoint's **render-gap penalty** `G`.
    - For the H1 contrast on ALOHA, take the per-seed-pair difference `G(U-sep) − G(S_A)` and run a two-sided paired t-test, α = 0.05 (no Holm; this is a validity check, not a hypothesis). Do the same for H2 (EF vs CP).
    - **Decision rule:** if the test is significant, the matching ALOHA result is reported with a render-gap caveat, and its confirmatory claim is downgraded to "conditional on the render gap". If it is not significant, report the CI and keep the claim. Franka is not checked: on the LIBERO eval suites the Day-0 MAE (7–9, measured against a different initial state, so an upper bound) showed no appearance gap like Object's (§3).
- **VLM retention:** POPE plus a 1k-question GQA subset. In the pilot, confirm the base SmolVLM2-500M scores at least 15 points above chance on each; replace any benchmark that fails.

---

## 7. Phases and gates
1. **Day 0: feasibility gate** (~0.5 day, ~1 GPU-hour). See Day-0 feasibility checks (`reports/day0.md`).
   - Simulators on aarch64 + Blackwell, render parity, action/state/frequency verification, RoboTwin task IDs fixed.
   - **Pre-registered fallback** if RoboTwin can't run on the Spark: (a) generate RoboTwin data and run its evaluation on a rented x86_64 GPU instance, copying checkpoints across; (b) if that also fails, switch Embodiment B to `gym-aloha` (MuJoCo, native aarch64, 14D ALOHA, 2 tasks). Option (b) is weaker, and the scope must then be restated.
2. **Phase 0: guardrails** (~0.5 day). All verification guardrails and invariant tests are written; invariant tests start as `xfail`.
3. **Phase P: pilot** (~25 GPU-hours).
   - **Throughput:** live vs. cached SigLIP; s/step per condition; slowdown when training and simulator rendering overlap.
   - **Seed and warmup (fixed 2026-12-11, before Phase P):** the pilot uses seed 99, which no matrix run uses, because the pilot picks *N* and `e*`. Matrix runs keep the pilot's 1,500 LR-warmup steps (`warmup_frac = 1500 / N`), so an *N*-step run matches the pilot's step-*N* cool-down branch (recipe amendment 2026-12-12: same constant phase, same cool-down).
   - **Convergence:** one CP U-sep run to 30k steps, with checkpoints saved on the finer Gold Standard grid **`5k / 7.5k / 10k / 15k / 20k / 30k`** (amended 2026-12-10, pre-registered before Phase P): open-loop error is evaluated on all 6 constant-rate checkpoints, and **full paired closed-loop evaluations** (`30 ep/task`, `16 spp`) run on the cool-down branches (`k → 1.1 k`, recipe amendment 2026-12-12) of the plateau window (`7.5k / 10k / 15k / 20k / 30k`, or `5k` if open-loop already saturates). Also verifies `euler_steps = 4` vs `10` on the 30k checkpoint's cool-down branch.
     - *N* is the smallest checkpoint in the grid whose success is within the 95% CI of the 30k checkpoint on **both** embodiments, *and* where 20k → 30k changes by less than 3 points (the plateau is confirmed).
     - **How the rule is applied (fixed 2026-12-11, before Phase P; `dualmorph/pilot.py`):** "within the CI" means at or above its lower end, and a drop from 20k to 30k counts as a plateau. 30k and 20k are rolled out first, then the rest from the smallest up, stopping at the first that qualifies; 5k is rolled out only if its open-loop error is within 5% of 30k's on both embodiments. The 4-step Euler rollouts are made only if the open-loop half of that test passes.
     - **If 20k → 30k still gains 3 points or more** (no plateau): cap *N* at 20k, and state in the write-up that the runs are horizon-limited. This is applied identically to every condition.
     - **Budget rule if *N* > 15k** (training cost scales with *N*): first drop the exploratory blocks (U-shared, FZ). If still over budget, drop the EF primary block to n = 3, which makes H2 descriptive only. Keep CP at n = 5 so H1 and H4 stay confirmatory. Cutting RoboTwin tasks saves only evaluation time (~3 GPU-hours), not training time.
   - **Gradient-norm share,** which fixes `e*` for H1-dir.
   - VQA floor check and probe-transfer floor check.
   - **Commit the pre-registration.**
4. **Phase M: the matrix** (§8), in this order: the CP block; five more CP seeds if H1 is inconclusive, or the EF block if H1 finds interference (§5); the exploratory runs. `python -m dualmorph.matrix` does all of it unattended.
5. **Phase A: analysis and write-up.** Results, mechanism, figures, preprint/blog.

---

## 8. Matrix and compute

These are placeholder rates; replace them with the pilot's measurements. GPU-hours per 1k steps: coupled unified (U-sep ≈ U-shared) 0.5; coupled specialist 0.3; frozen unified 0.2; frozen specialist 0.13; EF ≈ 0.2 × frozen + 0.8 × coupled. Costs below assume *N* = 15k.

| Block | Role | Runs | GPU-hours |
|---|---|---|---|
| CP × {S_F, S_A, U-sep} × 5 seeds | **Primary** (H1, H1-dir, H4) | 15 | 82.5 |
| EF × {S_F, S_A, U-sep} × 5 seeds | **Primary** (H2); run only where H1 is significant (§5) | 0, 10 or 15 | 0 to 73 |
| CP × U-shared × 3 seeds | Exploratory (head-sharing effect) | 3 | 22.5 |
| FZ × {S_F, S_A, U-shared} × 1 seed | Exploratory (Hancock replication, head-only reference) | 3 | 7 |
| **Training total** | | **36** | **~185** |

| Other item | GPU-hours |
|---|---|
| Evaluation (inference + SAPIEN rendering): about 1.5 h per unified checkpoint × 14, about 0.6 h per specialist checkpoint × 22 | ~34 |
| Day 0 + feature caching | ~4 |
| Phase 0 dry runs and debugging | ~10 |
| Pilot (30k run + 4 full evaluations + throughput tests) | ~25 |
| Harness parity (public SmolVLA LIBERO checkpoint) | ~2 |
| Analysis (CKA, probes, VQA) | ~6 |

| Tier | Subtotal | +20% buffer | Machine days (24/7) | MDE |
|---|---|---|---|---|
| **Recommended** (5 seeds in the primary sets) | ~266 | **~320 GPU-hours** | ~13 | ≈ 6 points (80% power, Holm) |
| Lean (3 seeds in the primary sets): **descriptive only, no confirmatory claims** | ~193 | **~230 GPU-hours** | ~10 | ≈ 13.9 points |
| Optional: held-out-robot adaptation (new soft prompt + LoRA at 10/50/100 demos vs. training from scratch, on a third RoboTwin embodiment) | | +~12 | | |

- **Why this is above the earlier ~140 GPU-hours:** paired specialists and seeds are required for valid inference, the separate-expert design is needed to isolate the VLM, and a convergence pilot is needed to choose *N*.
- **Gold Standard Runtime Update (2026-12-10, measured on idle Spark GB10):** With the free training/eval optimizations (training/eval runtime optimizations) plus the pre-registered Gold Standard amendments (`16 spp` OptiX, finer pilot grid projecting `N = 10k`, `30` paired ep/task, pilot-gated `4`-step Euler), keeping **all 36 runs** (`U-sep`, `U-shared`, `CP`, `EF`, `FZ`), exact unpruned `L = 16 / 64`-tok SmolVLA, clean BF16 + `fp32`-master `AdamW`, and full `n = 5` paired seeds: Phase P `~5.2 h` + Phase M Training `~26.2 h` + Phase M Evaluation `~18.5 h` (`15.0 h` RoboTwin + `3.5 h` LIBERO) + Phase A `~1.5 h` = **`~51.4 GPU-h` (`~61.7 GPU-h` with 20% buffer, ~2.1 machine days)** — down `3.1×` from the `~161.5 h` Phase 2 baseline (`5.2×` vs the original `~266 h` estimate).
- **Recipe amendment runtime (2026-12-12):** every run lasts `1.1 N` steps, the pilot adds one cool-down branch (`0.1 k` steps) per closed-loop checkpoint, and chunks are padded to `H_max = 60` (was 16). Re-measured U-sep CP (compiled, idle Spark): `0.47 s/step` (was `0.40` at `H_max = 16`, +17%). With `1.1 N` steps, matrix training costs about `1.3×` the 2026-12-10 projection; the pilot's 30k steps take about `3.9 h`, plus up to `~1.2 h` of cool-down branches.
- **Storage:** cached features ≈ 67 GB for LIBERO (273k frames × 2 views) + ≈ 66 GB for the RoboTwin subset (179,883 frames × 3 views, counted on Day 0 for the amended task set), about 133 GB. With raw data (~35 GB LIBERO + ~20 GB RoboTwin), envs, and checkpoints, the total is ≈ 230 GB.

---

## 9. Why this is worth doing, and future work
- **If VLM interference exists:** this is the first clean measurement of it (with only the VLM shared), with a mechanism (debiased gradient conflict per layer) and a mitigation test (expert-first warmup).
- **If it doesn't** (and the MDE is small): this is the first controlled evidence that coupling is safe across embodiments, which extends Hancock et al.'s recommendation.
- **Future work:** Knowledge Insulation with FAST and robot state in the prompt; vision-encoder coupling; more than two embodiments; VQA co-training as a mitigation.

---

## 10. Risks and mitigations

| Risk | Mitigation |
|---|---|
| RoboTwin / SAPIEN fails on aarch64 | Day-0 gate with the pre-registered fallback (§7) |
| Head interference mistaken for VLM interference | The primary design shares only the VLM (U-sep); no additivity assumption |
| Untrained or unequal conditioning | Conditioning is expert-side; invariant tests #1 and #14 |
| Semantic action-slot collision | Native-dimension per-embodiment projections; horizons matched in seconds with attention masking |
| Optimization differences between unified and specialist runs | Stratified 32 + 32 batches, sum-of-means loss, per-group clipping, same schedule, seed-paired init and data order (tests #13 and §7.5) |
| Expert-first switch artifacts | Static param groups, no AdamW state before the switch, LR ramp (test #6) |
| LIBERO ceiling | Evaluate Long and Goal; add open-loop error and perturbed LIBERO |
| Seed noise swamps effects | Paired t over 5 seeds; fixed equivalence margin; MDE reported; the seed (not the logged step) is the unit for H4 |
| Undertraining at *N* steps | *N* chosen by the convergence pilot with full evaluations; budget rule if *N* > 15k |
| Train/eval image mismatch | Render-parity check on Day 0 |
| Scooped | Timestamped pre-registration; post as soon as H1 and H4 results are in |

---

## Sources
- [Hancock et al. 2611.05249](https://www.alphaxiv.org/abs/2611.05249) · [Driess et al. 2505.23705](https://www.alphaxiv.org/abs/2505.23705) · [X-VLA 2510.10274](https://www.alphaxiv.org/abs/2510.10274) · [DyPES-VLA 2608.06374](https://www.alphaxiv.org/abs/2608.06374) · [AEGIS 2604.16067](https://www.alphaxiv.org/abs/2604.16067) · [ZETA 2609.02546](https://www.alphaxiv.org/abs/2609.02546) · [SCAP 2611.27187](https://www.alphaxiv.org/abs/2611.27187) · [APT 2606.12366](https://www.alphaxiv.org/abs/2606.12366)
- Web check: [LabVLA](https://arxiv.org/pdf/2606.13578) · [π Knowledge Insulation blog](https://www.pi.website/research/knowledge_insulation) · [VLA life-cycle survey](https://arxiv.org/pdf/2611.18372)
