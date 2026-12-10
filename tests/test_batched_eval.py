"""The batched evaluators and the fast RoboTwin server (runtime levers 06-09), checked against what they
replaced: frames of the Phase-2 server, the training-time forward pass, and a second identical run."""

import hashlib
import json
import re
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from dualmorph.config import EMBODIMENTS, H_MAX, ROBOTWIN_RT_SPP, Embodiment, TrainConfig

ROOT = Path(__file__).resolve().parents[1]
CAMS = EMBODIMENTS["aloha"].camera_keys


def _needs_robotwin():
    if not (ROOT / "envs/robotwin/bin/python").exists() or not (ROOT / "data/robotwin/extracted").is_dir():
        pytest.skip("needs the RoboTwin env and data")


def _needs_cuda():
    if not torch.cuda.is_available():
        pytest.skip("needs CUDA")


def _sim_memory_gb() -> float:
    """RSS + swap of every running simulator server."""
    pids = subprocess.run(["pgrep", "-f", "robotwin_sim_server.py"], capture_output=True, text=True).stdout.split()
    total = 0
    for pid in pids:
        try:
            status = Path(f"/proc/{pid}/status").read_text()
        except FileNotFoundError:
            continue
        total += sum(int(n) for n in re.findall(r"Vm(?:RSS|Swap):\s+(\d+)", status))
    return total / 1e6


@pytest.mark.slow
@pytest.mark.timeout(600)
def test_simulator_frees_a_task_when_it_moves_to_the_next():
    """2026-12-10: each task switch leaked ~1.2 GB, and 12 simulators filled the Spark's 121 GB."""
    from dualmorph.eval.robotwin import RoboTwinSim, eval_episodes

    _needs_robotwin()
    tasks = ("move_can_pot", "place_empty_cup", "handover_block", "place_can_basket")
    used = []
    with RoboTwinSim() as sim:
        for k in range(3):
            for task in tasks:
                seed, instruction = eval_episodes(task)[k]
                sim.reset(task, seed, k, instruction)
            used.append(_sim_memory_gb())
    assert used[0] > 1, "measured no simulator process"
    assert used[-1] - used[0] < 2.5, used


@pytest.mark.slow
@pytest.mark.timeout(900)
def test_simulator_frames_match_the_phase2_server():
    """Frames and state at every chunk boundary, terminal one included, equal the Phase-2 server's."""
    from dualmorph.data.episodes import ROBOTWIN_SETTING, read_episode
    from dualmorph.eval.robotwin import RoboTwinSim

    _needs_robotwin()
    data = ROOT / "data/robotwin/extracted"
    golden = json.loads((ROOT / "tests/golden/robotwin_phase2_frames.json").read_text())["frames"]
    differing = {}
    with RoboTwinSim(spp=32) as sim:
        for name, want in golden.items():
            task, k = name.split("/")
            seed = int((data / task / ROBOTWIN_SETTING / "seed.txt").read_text().split()[int(k)])
            actions = read_episode("aloha", data, task, f"episode{k}").actions
            got, m = [], sim.reset(task, seed, int(k), "x")
            for i in range(0, len(actions) + 13, 13):
                frames = np.stack([m[c] for c in CAMS])
                got.append(hashlib.sha256(frames.tobytes() + m["state"].tobytes()).hexdigest()[:16])
                if m["done"] or i >= len(actions):
                    break
                m = sim.step(actions[i : i + 13])
            if got != want:
                differing[name] = [i for i, (a, b) in enumerate(zip(got, want, strict=False)) if a != b]
    assert differing == {}


class _NoiseChunks:
    """act_batch policy with no model: each chunk is drawn from the episode's own stream."""

    def __init__(self, e: Embodiment) -> None:
        self.shape = (EMBODIMENTS[e].horizon, EMBODIMENTS[e].action_dim)
        self.calls = 0

    def act_batch(self, obs_list, streams) -> list[np.ndarray]:
        self.calls += 1
        return [0.1 * torch.randn(self.shape, generator=s.torch).numpy() for s in streams]


class _NeverCalled:
    def act_batch(self, obs_list, streams) -> list[np.ndarray]:
        raise AssertionError("a finished episode was run again")


@pytest.mark.slow
@pytest.mark.timeout(600)
def test_libero_eval_resumes_without_rerunning_finished_episodes(tmp_path):
    from dualmorph.eval.libero import evaluate_batched

    eps = [("libero_goal", 0, 0), ("libero_goal", 1, 0)]
    first = evaluate_batched(_NoiseChunks("franka"), eps, workers=2, episode_length=32, save_dir=tmp_path)
    again = evaluate_batched(_NeverCalled(), eps, workers=2, episode_length=32, save_dir=tmp_path)
    for a, b in zip(first, again, strict=True):
        np.testing.assert_array_equal(a.actions, b.actions)
        assert (a.suite, a.task_id, a.success, a.final_state_digest) == (
            b.suite, b.task_id, b.success, b.final_state_digest,
        )  # fmt: skip


@pytest.mark.slow
@pytest.mark.timeout(900)
def test_robotwin_eval_resumes_without_rerunning_finished_episodes(tmp_path):
    from dualmorph.eval.robotwin import evaluate_batched

    _needs_robotwin()
    eps = [("click_bell", 0), ("click_alarmclock", 0)]
    first = evaluate_batched(_NoiseChunks("aloha"), eps, workers=2, save_dir=tmp_path)
    again = evaluate_batched(_NeverCalled(), eps, workers=2, save_dir=tmp_path)
    for a, b in zip(first, again, strict=True):
        np.testing.assert_array_equal(a.actions, b.actions)
        assert (a.task, a.k, a.success, a.final_state_digest) == (b.task, b.k, b.success, b.final_state_digest)


def _real_policy(e: Embodiment):
    """The production evaluator around an untrained policy (real SmolVLM2 weights)."""
    from dualmorph.config import DATA_ROOTS
    from dualmorph.data.loaders import TrainingSet
    from dualmorph.eval.policy import CompiledDualMorphPolicy
    from dualmorph.models.vision import FrozenVision
    from dualmorph.train import load_policy, load_tokenizer

    cfg = TrainConfig(name="t", routing="coupled", topology="specialist", embodiments=(e,), seed=0, steps=1)
    ts = TrainingSet(e, DATA_ROOTS[e])
    return CompiledDualMorphPolicy(
        load_policy(cfg, "cuda"),
        FrozenVision("cuda").encode,
        load_tokenizer(),
        e,
        ts.state_stats,
        ts.action_stats,
    )


@pytest.mark.slow
@pytest.mark.timeout(900)
@pytest.mark.parametrize("e", ["franka", "aloha"])
def test_an_action_does_not_depend_on_which_requests_arrive_together(e):
    """Simulators finish in a different order every run, so batches differ; the actions must not."""
    from dualmorph.eval.policy import Obs
    from dualmorph.rng import make_stream

    _needs_cuda()
    policy, spec, rng = _real_policy(e), EMBODIMENTS[e], np.random.default_rng(0)
    obs = [
        Obs(
            tuple(rng.integers(0, 255, (*spec.image_hw, 3), dtype=np.uint8) for _ in range(spec.n_views)),
            ((policy.state_stats.q01 + policy.state_stats.q99) / 2).astype(np.float32),
            f"pick up object {i}",
        )
        for i in range(5)
    ]

    def run(ids: list[int]) -> dict[int, np.ndarray]:
        chunks = policy.act_batch([obs[i] for i in ids], [make_stream(i, e) for i in ids])
        return dict(zip(ids, chunks, strict=True))

    for ids in ([0], [1, 2], [3, 4, 0]):  # warm up: the first calls at a size run eagerly
        for _ in range(3):
            run(ids)
    alone = run([0])[0]
    for ids in ([0, 1, 2, 3, 4], [4, 0], [2, 3, 0]):
        np.testing.assert_array_equal(run(ids)[0], alone)


class _Recorder:
    """A policy that also keeps every (observation, action) of each episode, in order."""

    def __init__(self, policy):
        self.policy = policy
        self.calls: dict[int, list] = {}
        self.streams: list = []  # keeps the streams alive, so their ids stay unique

    def act_batch(self, obs_list, streams):
        out = self.policy.act_batch(obs_list, streams)
        for o, s, a in zip(obs_list, streams, out, strict=True):
            self.streams.append(s)
            self.calls.setdefault(id(s), []).append((o, np.array(a)))
        return out

    def episodes(self) -> dict:
        return {(c[0][0].instruction, c[0][0].state.tobytes()): c for c in self.calls.values()}


@pytest.mark.slow
@pytest.mark.timeout(1800)
def test_evaluating_the_same_checkpoint_twice_on_robotwin_gives_the_same_rollouts():
    """01 §7.7, on the production path. 2026-12-10: 0 of 48 rollouts repeated."""
    from dualmorph.eval import robotwin

    _needs_cuda()
    _needs_robotwin()
    policy = _real_policy("aloha")
    eps = [(t, k) for t in ("click_bell", "click_alarmclock") for k in (0, 1)]
    runs = [robotwin.evaluate_batched(policy, eps, workers=w) for w in (3, 4)]
    for a, b in zip(*runs, strict=True):
        np.testing.assert_array_equal(a.actions, b.actions)
        assert a.final_state_digest == b.final_state_digest


@pytest.mark.slow
@pytest.mark.timeout(1800)
def test_evaluating_the_same_checkpoint_twice_on_libero_differs_only_by_renderer_noise():
    """01 §7.7 for LIBERO. MuJoCo's GPU renderer is not exactly repeatable: for one frozen state, under 1%
    of renders differ, in 1 or 2 pixels by 1 level (Phase-2 code, idle GPU, 2026-12-11). Everything else
    is: two evaluations agree bit for bit up to an observation that differs by that much."""
    from dualmorph.eval import libero

    _needs_cuda()
    policy = _real_policy("franka")
    eps = [("libero_goal", t, i) for t in (0, 1) for i in (0, 1, 2)]
    runs = []
    for workers in (3, 4):
        recorder = _Recorder(policy)
        libero.evaluate_batched(recorder, eps, workers=workers, episode_length=80)
        runs.append(recorder.episodes())
    first, second = runs
    assert len(first) == len(eps) and first.keys() == second.keys()
    for key, calls in first.items():
        for (obs_a, act_a), (obs_b, act_b) in zip(calls, second[key], strict=False):
            np.testing.assert_array_equal(obs_a.state, obs_b.state)
            off = [np.abs(x.astype(int) - y) for x, y in zip(obs_a.images, obs_b.images, strict=True)]
            if any(d.any() for d in off):
                assert max(d.max() for d in off) <= 1 and sum((d.sum(-1) > 0).sum() for d in off) <= 8
                break  # another image gives another action, and from here another rollout
            np.testing.assert_array_equal(act_a, act_b)
        else:
            assert len(calls) == len(second[key])


def test_eval_policy_computes_what_training_computed():
    """The evaluator's forward pass equals the training one: bf16 weights under autocast, with
    positions, state, noise and flow time in fp32."""
    from dualmorph.data.normalize import QuantileStats
    from dualmorph.eval.policy import CompiledDualMorphPolicy, Obs
    from dualmorph.models.policy import PrefixInputs
    from dualmorph.rng import make_stream
    from tests._tiny import D_VLM, IMG_TOKENS, tiny_policy
    from tests.test_perf_parity import _FakeTokenizer

    _needs_cuda()
    spec = EMBODIMENTS["franka"]
    unit = {n: QuantileStats(q01=-np.ones(n, np.float32), q99=np.ones(n, np.float32)) for n in (8, 7)}
    rng = np.random.default_rng(0)
    feats = torch.from_numpy(rng.normal(size=(2, IMG_TOKENS, D_VLM)).astype(np.float32)).to("cuda", torch.bfloat16)
    state = rng.uniform(-1, 1, 8).astype(np.float32)
    evaluator = CompiledDualMorphPolicy(
        tiny_policy("specialist", ("franka",)),
        lambda imgs: feats,
        _FakeTokenizer(),
        "franka",
        unit[8],
        unit[7],
        compile_model=False,
    )
    blank = np.zeros((8, 8, 3), np.uint8)
    evaluator.reset(3)
    got = evaluator.act(Obs((blank, blank), state, "put the bowl on the plate"))

    train = tiny_policy("specialist", ("franka",)).cuda()
    for p in train.parameters():  # what FusedBF16MasterAdamW does at the start of a run
        p.data = p.data.to(torch.bfloat16)
    ids, text_mask = evaluator._tokenize(["put the bowl on the plate"])
    prefix = PrefixInputs(feats[None], torch.ones((1, 2), dtype=torch.bool, device="cuda"), ids, text_mask)
    a0 = torch.randn((1, H_MAX, spec.action_dim), generator=make_stream(3, "franka").torch).cuda()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        want = train.predict_chunk("franka", prefix, torch.from_numpy(state)[None].cuda(), a0)
    np.testing.assert_allclose(got, want[0].float().cpu().numpy(), atol=1e-6)


def test_spark_render_cache_key_names_the_renderer():
    """A cache rendered at another sample count must be refused, not read as today's renderer."""
    from dualmorph.eval.render_gap import spark_feature_key
    from dualmorph.models.vision import feature_key

    assert spark_feature_key() != feature_key()
    assert f"{ROBOTWIN_RT_SPP}spp" in spark_feature_key()


@pytest.mark.slow
@pytest.mark.timeout(1200)
def test_branched_expert_first_run_probes_the_same_diagnostic_batches(tmp_path):
    """Lever 05: an EF run branched at its switch step logs the H4 quantities a full run logs."""
    from dualmorph.config import OptimConfig
    from dualmorph.train import run

    _needs_cuda()
    common: dict[str, Any] = dict(
        routing="expert_first", seed=0, steps=12, batch_per_embodiment=4, expert_first_frac=1 / 3,
        ef_ramp_steps=4, diag_every=2, compile=False, optim=OptimConfig(warmup_frac=0.0),
    )  # fmt: skip
    unified = TrainConfig(name="u", topology="unified_sep_expert", embodiments=("franka", "aloha"), **common)
    assert unified.switch_step == 4
    full: list[dict] = []
    run(unified, log=full.append)
    branch_from = []
    for e in ("franka", "aloha"):
        run(
            TrainConfig(name=e, topology="specialist", embodiments=(e,), **common),
            max_steps=4,
            save_dir=tmp_path / e,
        )
        branch_from.append(tmp_path / e / "latest.pt")
    branched: list[dict] = []
    run(unified, log=branched.append, branch_from=branch_from)

    want = {r["step"]: r["h4_cross"] for r in full if "h4_cross" in r}
    got = {r["step"]: r["h4_cross"] for r in branched if "h4_cross" in r}
    assert want and got.keys() == want.keys()
    for step, v in want.items():
        # two identical full runs differ by up to 7e-5 (GPU nondeterminism); other batches, by 5e-3
        np.testing.assert_allclose(got[step], v, rtol=0, atol=2e-4, err_msg=f"step {step}")
