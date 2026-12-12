"""A four-day unattended run: crashes resume exactly, nothing overwrites a finished run, the disk does not
fill, and a dead or hung simulator stops an evaluation instead of stalling it (audit round 1)."""

import fcntl
import json
import os
import shutil
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch

from dualmorph import train
from dualmorph.config import EMBODIMENTS, Embodiment, OptimConfig, TrainConfig
from dualmorph.data.loaders import TrainingSet
from dualmorph.data.normalize import NormStats
from dualmorph.trainer import Trainer
from tests._tiny import BOTH, tiny_batch, tiny_policy

# --- training ---------------------------------------------------------------------------------------


class _Tokenizer:
    """Like a Hugging Face fast tokenizer, the padding length is shared state, not an argument."""

    length = 0

    def __call__(self, texts, *, max_length, **_):
        self.length = max_length
        time.sleep(0.001)
        ids = [[(sum(map(ord, t)) * (i + 1)) % 100 for i in range(self.length)] for t in texts]
        return {"input_ids": torch.tensor(ids), "attention_mask": torch.ones(len(texts), self.length)}


class _Set(TrainingSet):
    """A TrainingSet stand-in: 64 frames whose contents depend only on their indices."""

    fingerprint = "f" * 16

    def __init__(self, e: Embodiment, _root: Path):
        self.e: Embodiment = e
        spec = EMBODIMENTS[e]
        self.state_stats, self.action_stats = (
            NormStats(mean=np.zeros(n, np.float32), std=np.ones(n, np.float32))
            for n in (spec.state_dim, spec.action_dim)
        )

    def __len__(self) -> int:
        return 64

    def batch(self, idx, _cache, *, compact_views=False):
        b = tiny_batch(self.e, b=len(idx), seed=int(idx[0]) * 64 + int(idx[-1]))
        arrays = {"state": b.state, "actions": b.actions, "time_mask": b.time_mask, "view_mask": b.prefix.view_mask}
        return {
            "features": b.prefix.features,
            "instruction": [f"do {i}" for i in idx],
            **{k: v.numpy() for k, v in arrays.items()},
        }


@pytest.fixture
def tiny_run(monkeypatch):
    """train.run on the tiny model and fake data."""
    monkeypatch.setattr(train, "load_policy", lambda c, d: tiny_policy(c.topology, c.embodiments, c.seed).to(d))
    monkeypatch.setattr(train, "TrainingSet", _Set)
    monkeypatch.setattr(train, "FeatureCache", lambda *_: None)
    monkeypatch.setattr(train, "load_tokenizer", _Tokenizer)

    def go(cfg: TrainConfig, save_dir: Path, **kw: Any) -> dict[str, Any]:
        return train.run(cfg, log=lambda _: None, save_dir=save_dir, **{"device": "cpu", "resume_every": 5, **kw})

    return go


def _cfg(**kw: Any) -> TrainConfig:
    base: dict[str, Any] = dict(
        name="t", routing="coupled", topology="unified_sep_expert", embodiments=BOTH, seed=0, steps=12,
        batch_per_embodiment=2, diag_every=3, compile=False, optim=OptimConfig(warmup_frac=0.5),
    )  # fmt: skip
    return TrainConfig(**{**base, **kw})


def _records(d: Path) -> list[dict]:
    """The log without the run's provenance lines."""
    recs = [json.loads(line) for line in (d / "log.jsonl").read_text().splitlines()]
    return [r for r in recs if "git_sha" not in r]


class _PowerLoss(Exception):
    pass


def _crash_before_step(monkeypatch, n: int):
    real = Trainer.train_step

    def step(self, batches):
        if self.step == n:
            raise _PowerLoss
        return real(self, batches)

    monkeypatch.setattr(Trainer, "train_step", step)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize(
    "routing", [{"routing": "coupled"}, {"routing": "expert_first", "expert_first_frac": 0.25, "ef_ramp_steps": 4}]
)
def test_a_resumed_run_matches_an_uninterrupted_one(tiny_run, monkeypatch, tmp_path, device, routing):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("needs CUDA")
    cfg = _cfg(**routing)
    tiny_run(cfg, tmp_path / "whole", device=device)
    with monkeypatch.context() as m:
        _crash_before_step(m, 8)  # saved after 5 steps; the log already holds step 6
        with pytest.raises(_PowerLoss):
            tiny_run(cfg, tmp_path / "cut", device=device)
    with (tmp_path / "cut/log.jsonl").open("a") as f:
        f.write('{"step": 7, "lo')  # the power went out in the middle of a line
    tiny_run(cfg, tmp_path / "cut", device=device, resume=True)

    tol = 0.0 if device == "cpu" else 1e-4
    whole, cut = (torch.load(tmp_path / d / "step_12.pt", weights_only=False)["policy"] for d in ("whole", "cut"))
    for k, v in whole.items():
        torch.testing.assert_close(cut[k], v, rtol=0, atol=tol)
    want, got = _records(tmp_path / "whole"), _records(tmp_path / "cut")
    assert [r["step"] for r in got] == [r["step"] for r in want] == [0, 3, 6, 9, 11]
    for a, b in zip(got, want, strict=True):
        assert a.keys() == b.keys()
        for k in a:
            np.testing.assert_allclose(a[k], b[k], rtol=0, atol=10 * tol, err_msg=k)


def test_a_run_that_crashed_before_its_first_save_restarts_cleanly(tiny_run, monkeypatch, tmp_path):
    with monkeypatch.context() as m:
        _crash_before_step(m, 2)
        with pytest.raises(_PowerLoss):
            tiny_run(_cfg(), tmp_path / "r")
    tiny_run(_cfg(), tmp_path / "r", resume=True)
    assert [r["step"] for r in _records(tmp_path / "r")] == [0, 3, 6, 9, 11]


def test_a_finished_run_keeps_weights_but_no_optimizer_state(tiny_run, tmp_path):
    # 36 runs x ~5 GB of optimizer state do not fit on the Spark's disk.
    tiny_run(_cfg(checkpoints=(4,)), tmp_path / "r")
    assert {p.name for p in (tmp_path / "r").glob("*.pt")} == {"step_4.pt", "step_12.pt"}


def test_a_finished_run_is_never_overwritten(tiny_run, tmp_path):
    tiny_run(_cfg(), tmp_path / "r")
    before = {p.name: p.read_bytes() for p in (tmp_path / "r").iterdir()}
    with pytest.raises(FileExistsError):
        tiny_run(_cfg(), tmp_path / "r")
    tiny_run(_cfg(), tmp_path / "r", resume=True)  # nothing left to do
    assert {p.name: p.read_bytes() for p in (tmp_path / "r").iterdir()} == before
    with pytest.raises(ValueError, match="config"):
        tiny_run(_cfg(seed=1), tmp_path / "r", resume=True)


def test_resume_refuses_another_config(tiny_run, monkeypatch, tmp_path):
    with monkeypatch.context() as m:
        _crash_before_step(m, 8)
        with pytest.raises(_PowerLoss):
            tiny_run(_cfg(), tmp_path / "r")
    with pytest.raises(ValueError, match="config"):
        tiny_run(_cfg(seed=1), tmp_path / "r", resume=True)


def test_two_processes_cannot_share_a_run_directory(tiny_run, tmp_path):
    d = tmp_path / "r"
    d.mkdir()
    with (d / ".lock").open("w") as f:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with pytest.raises(BlockingIOError):
            tiny_run(_cfg(), d)


def test_a_run_does_not_start_on_a_nearly_full_disk(tiny_run, monkeypatch, tmp_path):
    monkeypatch.setattr(shutil, "disk_usage", lambda _: SimpleNamespace(free=5e9))
    with pytest.raises(OSError, match="free"):
        tiny_run(_cfg(), tmp_path / "r")


def test_the_disk_check_counts_only_branch_states_still_to_write(tiny_run, monkeypatch, tmp_path):
    """Kept state_<k>.pt files need room once: a resume must not ask for the ones already on disk."""
    monkeypatch.setattr(shutil, "disk_usage", lambda _: SimpleNamespace(free=25e9))
    cfg = _cfg(branch_points=(4, 8))
    with pytest.raises(OSError, match="needs 33"):
        tiny_run(cfg, tmp_path / "r")
    d = tmp_path / "s"
    d.mkdir()
    for k in (4, 8):
        (d / f"state_{k}.pt").touch()
    monkeypatch.setattr(shutil, "disk_usage", lambda _: SimpleNamespace(free=19e9))
    with pytest.raises(OSError, match="needs 20"):  # both states are on disk: only the base margin is asked
        tiny_run(cfg, d, resume=True)


def test_a_run_does_not_make_the_tree_dirty():
    # Training refuses a dirty tree, so an unignored run directory would block every run after the first.
    for d in ("runs", "evals"):
        subprocess.run(["git", "check-ignore", "-q", f"{d}/x/log.jsonl"], cwd=train.ROOT, check=True)


def test_token_cache_is_safe_to_share_between_threads():
    """The prefetcher and the H4 probe tokenise at the same time, at 24 (Franka) and 48 (ALOHA) tokens."""
    cache = train.TokenCache(_Tokenizer())
    wrong, start = [], threading.Barrier(2)

    def work(n: int):
        start.wait()
        for i in range(30):
            ids, _ = cache.encode([f"{n} {i}"], n)
            if ids.shape != (1, n):
                wrong.append(ids.shape)

    threads = [threading.Thread(target=work, args=(n,)) for n in (24, 48)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not wrong


# --- simulators -------------------------------------------------------------------------------------

_STUB = """
import os, sys, time
from multiprocessing.connection import Client
print("stub simulator started", flush=True)
open(sys.argv[2], "a").write(f"{os.getpid()}\\n")
c = Client(sys.argv[1], family="AF_UNIX")
c.recv_bytes()
if sys.argv[3] == "die":
    raise SystemExit("stub simulator died")
time.sleep(600)
"""


def _alive(pid: int) -> bool:
    try:
        return Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0] != "Z"
    except FileNotFoundError:
        return False


@pytest.fixture
def stub_sim(monkeypatch, tmp_path):
    """RoboTwinSim around a stub server with a given behaviour; returns the PIDs it started."""
    from dualmorph.eval import robotwin

    script, pids = tmp_path / "stub.py", tmp_path / "pids"
    script.write_text(_STUB)
    pids.touch()

    def use(behaviour: str) -> None:
        class Stub(robotwin.RoboTwinSim):
            timeout = 2.0

            def _command(self, address: str) -> str:
                if behaviour == "no start":
                    return "echo vulkan is broken; exit 1"
                return f"true && exec {sys.executable} {script} {address} {pids} {behaviour}"

        monkeypatch.setattr(robotwin, "RoboTwinSim", Stub)

    return SimpleNamespace(use=use, pids=lambda: [int(p) for p in pids.read_text().split()])


class _IdlePolicy:
    def act_batch(self, obs_list, streams):
        return [np.zeros((0, 14)) for _ in obs_list]


def _evaluate_two_episodes():
    from dualmorph.eval import robotwin

    return robotwin.evaluate_batched(_IdlePolicy(), [("click_bell", 0), ("click_bell", 1)], workers=2)


@pytest.mark.timeout(60)
def test_a_simulator_that_cannot_start_reports_why(stub_sim):
    stub_sim.use("no start")
    with pytest.raises(RuntimeError, match="vulkan is broken"):
        _evaluate_two_episodes()


@pytest.mark.timeout(60)
@pytest.mark.parametrize(("behaviour", "error"), [("hang", TimeoutError), ("die", RuntimeError)])
def test_a_hung_or_dead_simulator_ends_the_evaluation_and_leaves_no_process(stub_sim, behaviour, error):
    stub_sim.use(behaviour)
    with pytest.raises(error):
        _evaluate_two_episodes()
    assert len(stub_sim.pids()) == 2
    assert not any(_alive(p) for p in stub_sim.pids())


@pytest.mark.timeout(60)
@pytest.mark.parametrize("how", [signal.SIGTERM, signal.SIGKILL])
def test_a_busy_simulator_dies_with_its_evaluator(tmp_path, how):
    """The memory guard kills the evaluator; the simulators are what holds the memory."""
    script, pids = tmp_path / "stub.py", tmp_path / "pids"
    script.write_text(_STUB)
    pids.touch()
    evaluator = f"""
from dualmorph.eval import robotwin
class Stub(robotwin.RoboTwinSim):
    def _command(self, address):
        return f"true && exec {sys.executable} {script} {{address}} {pids} hang"
with Stub() as sim:
    sim.reset("click_bell", 0, 0, "ring it")
"""
    proc = subprocess.Popen([sys.executable, "-c", evaluator])
    while not pids.read_text().endswith("\n"):
        time.sleep(0.1)
    time.sleep(1.0)  # the simulator is now busy with the episode, not waiting for a message
    sim = int(pids.read_text())
    proc.send_signal(how)
    proc.wait()
    time.sleep(0.5)
    alive = _alive(sim)
    if alive:
        os.kill(sim, signal.SIGKILL)
    assert not alive


def test_bash_hands_its_process_to_the_simulator():
    """Else only bash, and not the simulator, would die with the evaluator."""
    from dualmorph.eval.robotwin import RoboTwinSim

    assert " exec " in RoboTwinSim()._command("sock").split("&&")[-1]


def _silent_worker(jobs, episode_length, conn):
    Path(os.environ["STUB_PIDS"]).open("a").write(f"{os.getpid()}\n")
    time.sleep(600)


@pytest.mark.slow
@pytest.mark.timeout(120)
def test_a_hung_libero_worker_ends_the_evaluation_and_leaves_no_process(monkeypatch, tmp_path):
    from dualmorph.eval import libero

    monkeypatch.setenv("STUB_PIDS", str(tmp_path / "pids"))
    monkeypatch.setattr(libero, "_batched_sim_worker", _silent_worker)
    monkeypatch.setattr(libero, "WORKER_TIMEOUT_S", 15.0)
    with pytest.raises(TimeoutError):
        libero.evaluate_batched(_IdlePolicy(), [("libero_goal", 0, i) for i in (0, 1)], workers=2)
    pids = [int(p) for p in (tmp_path / "pids").read_text().split()]
    assert len(pids) == 2 and not any(_alive(p) for p in pids)
