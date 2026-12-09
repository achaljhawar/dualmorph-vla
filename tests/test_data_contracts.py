"""01 §7.5 data contracts. The matched-design contract is checkable from configs today."""

import json
import subprocess
from pathlib import Path

import h5py
import numpy as np
import pytest
from PIL import Image

from dualmorph.config import N_TRAIN_FRAMES, RENDER_PARITY_MAE, ROBOTWIN_TASKS, TrainConfig, assert_matched_design
from dualmorph.data.episodes import list_episodes, read_episode
from dualmorph.data.images import decode_frame
from dualmorph.data.loaders import TrainingSet
from dualmorph.data.splits import split_episodes
from tests.test_episodes import _robotwin_episode

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = ROOT / "configs"


def test_pilot_configs_are_matched_design():
    u = TrainConfig.from_yaml(CONFIGS / "pilot_cp_usep.yaml")
    for s in ("pilot_sf_cp.yaml", "pilot_sa_cp.yaml"):
        assert_matched_design(u, TrainConfig.from_yaml(CONFIGS / s))


@pytest.mark.parametrize("path", sorted(CONFIGS.glob("*.yaml")), ids=lambda p: p.name)
def test_every_shipped_config_validates(path):
    TrainConfig.from_yaml(path)


# Batch schema (native dims, time/view masks, instruction, train-only stats): tests/test_batch.py.


# Stratified 32 + 32 sampler and data-order pairing: tests/test_sampler.py.


def test_training_loader_never_yields_heldout_episodes(tmp_path):
    # Split rules are tested in tests/test_splits.py; here the loader must apply them.
    for k in range(20):
        _robotwin_episode(tmp_path, "click_bell", k, np.full((k + 3, 14), k, dtype=np.float64))
    split = split_episodes(list_episodes("aloha", tmp_path))

    ts = TrainingSet("aloha", tmp_path)

    seen = {ts.episode_of(i) for i in range(len(ts))}
    assert seen == {("click_bell", e) for e in split.train["click_bell"]}
    assert len(ts) == sum(int(e.removeprefix("episode")) + 2 for e in split.train["click_bell"])  # T = k + 3 - 1
    assert ts.fingerprint == split.fingerprint()  # logged at step 0


@pytest.mark.slow
def test_robotwin_decode_matches_sim_render_in_rgb():
    """Real frame 0 vs the Day-0 OptiX sim render of the same seed: RGB fits, the swap does not."""
    ep = ROOT / "data/robotwin/extracted/move_playingcard_away/aloha-agilex_clean_50/data/episode0.hdf5"
    png = ROOT / "reports/day0_robotwin_parity_move_playingcard_away_ep0_optix.png"
    if not (ep.exists() and png.exists()):
        pytest.skip("needs RoboTwin data and the Day-0 parity render")
    with h5py.File(ep) as f:
        ds = f["observation/head_camera/rgb"]
        assert isinstance(ds, h5py.Dataset)
        frame = decode_frame(bytes(ds[0]), "aloha").astype(np.float32)
    sim = np.asarray(Image.open(png).convert("RGB"))[:, : frame.shape[1]].astype(np.float32)
    mae, mae_swapped = np.abs(sim - frame).mean(), np.abs(sim - frame[..., ::-1]).mean()
    assert mae < RENDER_PARITY_MAE["aloha"]["head"] < mae_swapped


@pytest.mark.slow
@pytest.mark.timeout(900)
@pytest.mark.parametrize("embodiment", ["franka", "aloha"])
def test_feature_cache_matches_live(embodiment):
    """20 random cached frames == live encoding of the same frames (tools/build_feature_cache.py)."""
    import torch

    from dualmorph.data.features import FeatureCache
    from dualmorph.models.vision import FrozenVision, feature_key

    data = {"franka": ROOT / "data/libero_hfvla", "aloha": ROOT / "data/robotwin/extracted"}[embodiment]
    cache_root = ROOT / "data/features"
    if not (cache_root / embodiment / "manifest.json").exists() or not torch.cuda.is_available():
        pytest.skip("needs the built feature cache and a GPU")
    cache = FeatureCache(cache_root, embodiment, key=feature_key())
    eps = [(t, e) for t, es in list_episodes(embodiment, data).items() for e in es]
    rng = np.random.default_rng(0)
    enc = FrozenVision("cuda")

    for j in rng.choice(len(eps), 20, replace=False):
        task, e = eps[j]
        ep = read_episode(embodiment, data, task, e)
        t = int(rng.integers(len(ep.actions)))
        cams = ep.frames.keys()
        live = enc.encode(np.stack([decode_frame(ep.frames[c][t], embodiment) for c in cams])).float().cpu()
        cos = torch.nn.functional.cosine_similarity(cache.get(task, e, t).float(), live, dim=-1)
        assert cos.min() > 0.999, (task, e, t, float(cos.min()))


@pytest.mark.slow
@pytest.mark.timeout(1800)
def test_robotwin_conversion_replay(tmp_path):
    """Loader actions, replayed on the Spark, reproduce the success of the recorded-qpos replay (Day 0).

    One episode from each of 10 tasks, taken from those whose raw replay succeeded in
    reports/day0_robotwin_<task>_optix_replay10.json.
    """
    root = ROOT / "data/robotwin/extracted"
    reports = [ROOT / f"reports/day0_robotwin_{t}_optix_replay10.json" for t in ROBOTWIN_TASKS[:10]]
    if not (root.is_dir() and all(r.exists() for r in reports)):
        pytest.skip("needs RoboTwin data and the Day-0 10-episode replay reports")
    picks = {}
    for task, rep in zip(ROBOTWIN_TASKS[:10], reports, strict=True):
        k = next(e["episode"] for e in json.loads(rep.read_text())["episodes"] if e["replay_success"])
        picks[f"{task}/episode{k}"] = read_episode("aloha", root, task, f"episode{k}").actions
    np.savez(tmp_path / "actions.npz", **picks)

    cmd = (
        ". tools/robotwin_env.sh && cd third_party/RoboTwin && ../../envs/robotwin/bin/python -W ignore "
        f"../../tools/robotwin_replay_actions.py {tmp_path / 'actions.npz'}"
    )
    out = subprocess.run(["bash", "-c", cmd], cwd=ROOT, capture_output=True, text=True, check=True).stdout
    results = [json.loads(line) for line in out.splitlines() if line.startswith("{")]

    assert [r["task"] + "/" + r["episode"] for r in results] == list(picks)
    assert all(r["success"] for r in results), [r for r in results if not r["success"]]


@pytest.mark.slow
@pytest.mark.timeout(600)
def test_every_libero_episode_reads_back_complete():
    """Day 1: the download's meta file indices are stale, so the reader scans files; check it finds every frame."""
    import pyarrow.parquet as pq

    root = ROOT / "data/libero_hfvla"
    if not root.is_dir():
        pytest.skip("needs the LIBERO dataset")
    meta = pq.read_table(root / "meta/episodes", columns=["episode_index", "length"]).to_pylist()
    lengths = {str(m["episode_index"]): m["length"] for m in meta}

    listed = list_episodes("franka", root)
    got = {e: len(read_episode("franka", root, task, e).actions) for task, eps in listed.items() for e in eps}

    assert len(listed) == 40 and got == lengths  # 40 tasks, 1,693 episodes (01a §3)


@pytest.mark.slow
@pytest.mark.parametrize("embodiment", ["franka", "aloha"])
def test_training_split_frame_count_is_pinned(embodiment):
    # --dry-run checks stratification and the epoch math against N_TRAIN_FRAMES without reading the data.
    from dualmorph.config import DATA_ROOTS

    assert len(TrainingSet(embodiment, DATA_ROOTS[embodiment])) == N_TRAIN_FRAMES[embodiment]
