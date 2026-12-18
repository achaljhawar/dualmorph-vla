# third_party (not tracked: pinned by commit, our edits are in `patches/`)

Reproduces the Day-0 setup on the DGX Spark (aarch64, GB10 sm_121, CUDA 13.0, driver 580).
Exact versions of the RoboTwin env: `envs/robotwin.lock.txt`. Findings: `reports/day0.md`.

| Source | Pin | License | Our changes |
| :-- | :-- | :-- | :-- |
| RoboTwin-Platform/RoboTwin | `1170211` | MIT | none to tracked files; assets downloaded + `scripts/update_embodiment_config_path.py` |
| NVlabs/curobo (at `RoboTwin/envs/curobo`) | `d64c4b0` (v0.7.8) | NVIDIA Non-Commercial (research/eval only) | rename `lerp` → `helper_lerp` via `sed` below (`lerp` clashes with `std::lerp` under CUDA 13) |
| haosulab/MPlib | `86376ca` (v0.2.1) | MIT | `patches/mplib-v0.2.1-aarch64.patch` (from `patches/patch_mplib.py` + hand edits) |
| haosulab/SAPIEN | `3.0.3` (aarch64 wheel) | MIT | post-install `urdf_loader.py` utf-8 edit + `patchelf` below |
| Lifelong-Robot-Learning/LIBERO (`hf-libero`) | `0.1.5` (via `lerobot[libero]`) | MIT | none (used via `uv.lock`) |
| huggingface/lerobot (incl. SmolVLA) | `0.7.0` (`uv.lock`) | Apache-2.0 | none |
| HuggingFaceTB/SmolVLM2-500M-Video-Instruct | HF weights | Apache-2.0 | none (first 16 text layers + frozen SigLIP) |

## RoboTwin env (`envs/robotwin`, Python 3.11, numpy 1.26 ABI)

1. `uv venv -p 3.11 envs/robotwin`, then install `envs/robotwin.lock.txt` (torch 2.15.0 from PyPI,
   the SAPIEN 3.0.3 aarch64 wheel from the SAPIEN GitHub release; `mplib` and `curobo` are built
   locally in steps 2–3 rather than pinned to machine-specific `file://` paths).
2. **MPlib** has no aarch64 wheel. Apply `patches/mplib-v0.2.1-aarch64.patch` and build in docker
   with `dev/build_wheels.sh` (manylinux2014_aarch64 base, CMake policy 3.5, Boost from
   archives.boost.io, clang/mkdoc step removed since the docstrings are committed, `libclang` build
   dependency removed, `--network host -w /MPlib`). Install the resulting cp311 aarch64 wheel.
3. **cuRobo** *(NVIDIA Non-Commercial License — research/evaluation use only)*: rename the four `lerp(` overloads in `src/curobo/curobolib/cpp/helper_math.h` so they do not clash with `std::lerp` under CUDA 13:
   ```bash
   sed -i 's/ lerp(/ helper_lerp(/g' third_party/RoboTwin/envs/curobo/src/curobo/curobolib/cpp/helper_math.h
   ```
   Then build:
   `CUDA_HOME=/usr/local/cuda TORCH_CUDA_ARCH_LIST="12.0+PTX" uv pip install --no-build-isolation -e third_party/RoboTwin/envs/curobo`
   (needs `scikit-build-core` for xatlas). Its core tests pass on GB10 (29/29).
4. Post-install edits inside site-packages:
   - the two `sed` edits from RoboTwin `scripts/_install.sh`: SAPIEN `wrapper/urdf_loader.py`
     (utf-8) and mplib `planner.py` (drop `or collide`);
   - `patchelf --replace-needed librt-2-4cc790af.28.so librt.so.1` on SAPIEN's libraries (the
     vendored librt needs GLIBC_PRIVATE).
5. Runtime: `. tools/robotwin_env.sh` (system libvulkan + NVIDIA ICD). Import `open3d` before
   `sapien` (the reverse order segfaults on aarch64). Use the `optix` ray-tracing denoiser
   (`RT_DENOISER=optix` in the Day-0 tools): SAPIEN's bundled OIDN has no sm_121 code.

## Data
- RoboTwin: HF `TianxingChen/RoboTwin2.0` (MIT), only `dataset/<task>/aloha-agilex_clean_50.zip` for
  the 16 pre-specified tasks, plus `embodiments.zip`, `objects.zip` and `background_texture.zip`
  unzipped into `RoboTwin/assets/`. Decode stored JPEGs with `RoboTwin/data/decode_image_bit.py`
  (legacy format: PIL swaps red and blue).
- LIBERO: HF `HuggingFaceVLA/libero` (Apache-2.0 / MIT upstream LIBERO) into `data/libero_hfvla`.
