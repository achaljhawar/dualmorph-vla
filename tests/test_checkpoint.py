"""Evaluating one checkpoint: the right weights, the right frames, and never two evaluations in one place."""

import json

import numpy as np
import pytest
import torch

from dualmorph.batch import TokenCache
from dualmorph.config import EMBODIMENTS, TrainConfig
from dualmorph.data.features import FeatureCache
from dualmorph.data.heldout import HeldOutSet
from dualmorph.data.normalize import NormStats
from dualmorph.eval import checkpoint
from dualmorph.eval.checkpoint import Checkpoint
from tests._tiny import tiny_policy
from tests.test_batch import _ramp_tasks

CFG = TrainConfig(name="r", routing="coupled", topology="specialist", embodiments=("aloha",), seed=0, steps=5)
STATS = {"mean": np.full(14, 50.0, np.float32), "std": np.full(14, 50.0, np.float32)}


def _save(path, seed=0, split="s" * 16):
    data = {"aloha": {"split_fingerprint": split, "state_stats": STATS, "action_stats": STATS}}
    weights = tiny_policy("specialist", ("aloha",), seed).state_dict()
    torch.save({"step": 5, "config": CFG.model_dump(mode="json"), "policy": weights, "data": data}, path)
    return Checkpoint(path)


def test_a_checkpoint_gives_back_its_weights_and_statistics(tmp_path, monkeypatch):
    monkeypatch.setattr(checkpoint, "load_policy", lambda c, d: tiny_policy(c.topology, c.embodiments, c.seed).to(d))
    ck = _save(tmp_path / "a.pt", seed=3)
    want = tiny_policy("specialist", ("aloha",), 3).state_dict()
    for k, v in ck.policy("cpu").state_dict().items():
        assert torch.equal(v, want[k]), k
    state, action = ck.stats("aloha")
    assert state.std[0] == 50.0 and action.mean.shape == (14,)


def test_a_checkpoint_from_before_the_normalization_change_is_refused_by_name(tmp_path):
    old = {"q01": np.zeros(14, np.float32), "q99": np.ones(14, np.float32)}
    data = {"aloha": {"split_fingerprint": "s" * 16, "state_stats": old, "action_stats": old}}
    torch.save({"step": 5, "config": CFG.model_dump(mode="json"), "policy": {}, "data": data}, tmp_path / "o.pt")
    with pytest.raises(ValueError, match="quantile"):
        Checkpoint(tmp_path / "o.pt").stats("aloha")


def test_rollouts_of_two_checkpoints_never_mix(tmp_path, monkeypatch):
    a, b = _save(tmp_path / "a.pt", seed=0), _save(tmp_path / "b.pt", seed=1)
    assert a.digest == _save(tmp_path / "a2.pt", seed=0).digest != b.digest
    for part in ("success", "open_loop"):
        (tmp_path / "out").mkdir(exist_ok=True)
        (tmp_path / "out" / f"{part}.json").write_text("{}")
    checkpoint.evaluate(tmp_path / "a.pt", tmp_path / "out")  # everything is there already
    checkpoint.evaluate(tmp_path / "a.pt", tmp_path / "out")
    with pytest.raises(ValueError, match="another evaluation"):
        checkpoint.evaluate(tmp_path / "b.pt", tmp_path / "out")
    with pytest.raises(ValueError, match="another evaluation"):
        checkpoint.evaluate(tmp_path / "a.pt", tmp_path / "out", euler_steps=4)


class _NoPolicy:
    def act_batch(self, obs_list, streams):
        raise NotImplementedError


def test_only_the_tasks_of_the_main_score_are_rolled_out(tmp_path, monkeypatch):
    from dualmorph.eval import robotwin

    asked: list[list[tuple[str, int]]] = []
    monkeypatch.setattr(robotwin, "evaluate_batched", lambda policy, schedule, save_dir: asked.append(schedule) or [])
    for all_tasks in (False, True):
        checkpoint.rollout_success(_NoPolicy(), "aloha", 30, tmp_path, all_tasks)
    main, everything = ({t for t, _ in schedule} for schedule in asked)
    assert [len(schedule) for schedule in asked] == [11 * 30, 16 * 30]
    assert everything - main == {
        "open_microwave", "press_stapler", "click_alarmclock", "click_bell", "move_playingcard_away"
    }  # fmt: skip


def test_libero_schedule_is_30_episodes_of_each_long_and_goal_task():
    eps = checkpoint.libero_schedule(30)
    assert len(eps) == len(set(eps)) == 600
    assert {s for s, _, _ in eps} == {"libero_goal", "libero_10"} and {t for _, t, _ in eps} == set(range(10))


class _Zeros(FeatureCache):
    def __init__(self, *_):
        pass

    def get(self, task, episode_id, t):
        return torch.zeros((3, 64, 960), dtype=torch.bfloat16)


class _Tokenizer:
    def __call__(self, texts, *, max_length, **_):
        return {"input_ids": torch.zeros(len(texts), max_length, dtype=torch.long),
                "attention_mask": torch.ones(len(texts), max_length)}  # fmt: skip


def test_heldout_errors_cover_every_frame_in_order_whatever_the_batch_size(tmp_path, monkeypatch):
    _ramp_tasks(tmp_path)
    stats = NormStats(**STATS)
    frames = HeldOutSet("aloha", tmp_path, stats, stats)
    assert len(frames) > 3

    def errors(policy, e, batch, keys, k, steps):
        assert steps == 4 and batch.prefix.features.shape[1] == EMBODIMENTS[e].n_views
        assert len(keys) == len(batch.state)
        return batch.state[None, :, 0] + torch.arange(k)[:, None]  # the frame's own (normalized) qpos

    monkeypatch.setattr(checkpoint, "open_loop_errors", errors)
    monkeypatch.setattr(checkpoint, "BATCH", 3)
    err = checkpoint.heldout_errors(
        tiny_policy("specialist", ("aloha",)), frames, _Zeros(), TokenCache(_Tokenizer()), 4
    )
    assert err.shape == (8, len(frames))
    qpos = [10.0 + int(k.split("/")[-1]) for k in frames.keys]
    np.testing.assert_allclose(err[2], np.array(qpos) / 50 - 1 + 2, atol=1e-6)


def test_heldout_frames_can_be_thinned(tmp_path):
    _ramp_tasks(tmp_path)
    stats = NormStats(**STATS)
    every = HeldOutSet("aloha", tmp_path, stats, stats).keys
    thin = HeldOutSet("aloha", tmp_path, stats, stats, every=4).keys
    assert thin == [k for k in every if int(k.split("/")[-1]) % 4 == 0] and 0 < len(thin) < len(every)


@pytest.fixture
def ramp_data(tmp_path, monkeypatch):
    _ramp_tasks(tmp_path / "data")
    monkeypatch.setattr(checkpoint, "DATA_ROOTS", {"aloha": tmp_path / "data"})
    monkeypatch.setattr(checkpoint, "FeatureCache", lambda root, e, key: "spark" if "spp" in key else "dataset")
    stats = NormStats(**STATS)
    return HeldOutSet("aloha", tmp_path / "data", stats, stats)


def test_render_gap_compares_the_same_frames(tmp_path, monkeypatch, ramp_data):
    """The replay ends early, so only its frames count; they are half a unit worse on the Spark."""
    episode = ramp_data.keys[0].rsplit("/", 1)[0]
    n = len(ramp_data)

    def errors(policy, frames, features, tokens, euler_steps):
        t = np.array([float(k.split("/")[-1]) for k in frames.keys])
        return np.stack([t, t + 1]) + (0.5 if features == "spark" else 0.0)

    monkeypatch.setattr(checkpoint, "heldout_errors", errors)
    monkeypatch.setattr(checkpoint, "OPEN_LOOP_EVERY", 2)
    monkeypatch.setattr(checkpoint, "replayed_frames", lambda: {episode: n - 2})
    ck = _save(tmp_path / "a.pt", split=ramp_data.fingerprint)
    out = checkpoint.open_loop(ck, tiny_policy("specialist", ("aloha",)), "aloha", TokenCache(None), 10)
    assert out["render_gap"] == pytest.approx(0.5)
    kept = [t for t in range(n) if t % 2 == 0]
    assert out["frames"] == len(kept)
    assert out["min"] == pytest.approx(np.mean(kept)) and out["mean"] == pytest.approx(np.mean(kept) + 0.5)


def test_open_loop_refuses_another_split(tmp_path, ramp_data):
    ck = _save(tmp_path / "a.pt", split="another split")
    with pytest.raises(ValueError, match="split"):
        checkpoint.open_loop(ck, tiny_policy("specialist", ("aloha",)), "aloha", TokenCache(None), 10)


@pytest.mark.slow
@pytest.mark.timeout(1800)
def test_open_loop_of_the_real_model_on_the_real_heldout_frames(tmp_path, monkeypatch):
    """Both renders of the held-out RoboTwin frames go through the real policy (01a §6)."""
    from dualmorph.config import DATA_ROOTS, SPARK_FEATURE_ROOT
    from dualmorph.data.loaders import TrainingSet
    from dualmorph.models.pretrained import load_policy, load_tokenizer

    if not torch.cuda.is_available() or not (SPARK_FEATURE_ROOT / "aloha" / "replays.json").exists():
        pytest.skip("needs the GPU and tools/build_spark_heldout_cache.py")
    ts = TrainingSet("aloha", DATA_ROOTS["aloha"])

    stats = {"state_stats": ts.state_stats, "action_stats": ts.action_stats}
    data = {"split_fingerprint": ts.fingerprint} | {k: {"mean": s.mean, "std": s.std} for k, s in stats.items()}
    saved = {"step": 0, "config": CFG.model_dump(mode="json"), "policy": {}, "data": {"aloha": data}}
    torch.save(saved, tmp_path / "c.pt")
    monkeypatch.setattr(checkpoint, "OPEN_LOOP_EVERY", 50)
    policy = load_policy(CFG, "cuda").eval()
    out = checkpoint.open_loop(Checkpoint(tmp_path / "c.pt"), policy, "aloha", TokenCache(load_tokenizer()), 4)
    assert out["frames"] > 100 and 0 < out["min"] < out["mean"] < 50
    assert 0 < abs(out["render_gap"]) < out["mean"]
    assert json.dumps(out)
