"""RoboTwin evaluator (01 §7.7). The simulator runs in the RoboTwin env (tools/robotwin_sim_server.py);
the policy runs here. Day-0 fixes and our contracts:

- the OptiX denoiser (ROBOTWIN_RT_DENOISER): SAPIEN's OIDN fails silently on GB10;
- eval seeds and instructions are frozen once, expert-filtered on the Spark (reports/robotwin_eval_seeds),
  so every condition faces the same scenes with the same words;
- every rollout records seed, instruction and executed actions, and replays exactly.
"""

from __future__ import annotations

import hashlib
import json
import multiprocessing as mp
import os
import queue
import subprocess
import tempfile
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from multiprocessing.connection import Listener
from multiprocessing.queues import Queue
from pathlib import Path

import numpy as np

from dualmorph.config import EMBODIMENTS, ROBOTWIN_RT_DENOISER
from dualmorph.eval import wire
from dualmorph.eval.policy import Obs, Policy

ROOT = Path(__file__).resolve().parents[3]
SEEDS = ROOT / "reports" / "robotwin_eval_seeds"


def eval_episodes(task: str) -> list[tuple[int, str]]:
    """The frozen (seed, instruction) list of one task, in order."""
    d = json.loads((SEEDS / f"{task}.json").read_text())
    return [(a["seed"], a["instruction"]) for a in d["admitted"]]


class RoboTwinSim:
    """A RoboTwin simulator process. Use as a context manager."""

    def __enter__(self) -> RoboTwinSim:
        self._dir = tempfile.TemporaryDirectory()
        address = os.path.join(self._dir.name, "sim.sock")
        listener = Listener(address, family="AF_UNIX")
        cmd = (
            f". {ROOT}/tools/robotwin_env.sh && cd {ROOT}/third_party/RoboTwin && "
            f"RT_DENOISER={ROBOTWIN_RT_DENOISER} {ROOT}/envs/robotwin/bin/python -W ignore "
            f"{ROOT}/tools/robotwin_sim_server.py {address}"
        )
        self._log = open(os.path.join(self._dir.name, "sim.log"), "w")  # noqa: SIM115
        self._proc = subprocess.Popen(["bash", "-c", cmd], stdout=self._log, stderr=subprocess.STDOUT)
        self._conn = listener.accept()
        listener.close()
        return self

    def __exit__(self, *exc) -> None:
        try:
            wire.send(self._conn, {"cmd": "close"})
            wire.recv(self._conn)
        finally:
            self._proc.wait(timeout=60)
            self._log.close()
            self._dir.cleanup()

    def _call(self, msg: dict) -> dict:
        wire.send(self._conn, msg)
        return wire.recv(self._conn)

    def reset(self, task: str, seed: int, k: int, instruction: str) -> dict:
        return self._call({"cmd": "reset", "task": task, "seed": seed, "k": k, "instruction": instruction})

    def step(self, actions: np.ndarray) -> dict:
        return self._call({"cmd": "step", "actions": np.asarray(actions, dtype=np.float64)})


def to_obs(m: dict, instruction: str) -> Obs:
    return Obs(tuple(m[c] for c in EMBODIMENTS["aloha"].camera_keys), m["state"], instruction)


@dataclass(frozen=True)
class Rollout:
    task: str
    k: int
    seed: int
    instruction: str
    actions: np.ndarray  # (N, 14) as sent, in order
    success: bool
    final_state_digest: str  # sha256 of the final qpos and camera frames

    def save(self, path: Path) -> None:
        np.savez(path, **self.__dict__)

    @classmethod
    def load(cls, path: Path) -> Rollout:
        d = np.load(path)
        return cls(
            str(d["task"]),
            int(d["k"]),
            int(d["seed"]),
            str(d["instruction"]),
            d["actions"],
            bool(d["success"]),
            str(d["final_state_digest"]),
        )


def _digest(m: dict) -> str:
    h = hashlib.sha256(m["state"].tobytes())
    for c in EMBODIMENTS["aloha"].camera_keys:
        h.update(m[c].tobytes())
    return h.hexdigest()


def _run(sim: RoboTwinSim, task: str, k: int, seed: int, instruction: str, next_actions) -> Rollout:
    m = sim.reset(task, seed, k, instruction)
    executed: list[np.ndarray] = []
    while not m["done"]:
        chunk = np.asarray(next_actions(m, len(executed)))
        if len(chunk) == 0:  # a policy that stops acting, or a replay out of actions
            break
        before = m["steps"]
        m = sim.step(chunk)
        executed.extend(chunk[: m["steps"] - before])  # the server stops mid-chunk on success or the step limit
    return Rollout(task, k, seed, instruction, np.asarray(executed).reshape(-1, 14), bool(m["success"]), _digest(m))


def rollout(policy: Policy, sim: RoboTwinSim, task: str, k: int) -> Rollout:
    """Episode k of task's frozen eval list."""
    seed, instruction = eval_episodes(task)[k]
    policy.reset(seed)
    return _run(sim, task, k, seed, instruction, lambda m, _: policy.act(to_obs(m, instruction)))


def replay(sim: RoboTwinSim, r: Rollout) -> Rollout:
    return _run(sim, r.task, r.k, r.seed, r.instruction, lambda _, t: r.actions[t:])


def _worker(make_policy: Callable[[], Policy], jobs: list[tuple[int, tuple[str, int]]], out: Queue) -> None:
    policy = make_policy()
    with RoboTwinSim() as sim:
        for i, (task, k) in jobs:
            out.put((i, rollout(policy, sim, task, k)))


def evaluate(make_policy: Callable[[], Policy], episodes: Sequence[tuple[str, int]], workers: int = 1) -> list[Rollout]:
    """Roll out (task, k) episodes of the frozen eval lists over `workers` simulator processes, each with
    its own policy from make_policy (picklable; workers are spawned). Episodes never share a policy call
    and each is seeded by policy.reset, so the rollouts do not depend on the worker count. Results come
    back in the order of `episodes`. Parallel sims time-share the GPU renderer (~2.4x at 4-8, Day 2)."""
    jobs = list(enumerate(episodes))
    if workers == 1:
        policy = make_policy()
        with RoboTwinSim() as sim:
            return [rollout(policy, sim, task, k) for _, (task, k) in jobs]
    ctx = mp.get_context("spawn")
    out = ctx.Queue()
    procs = [ctx.Process(target=_worker, args=(make_policy, jobs[w::workers], out)) for w in range(workers)]
    for proc in procs:
        proc.start()
    results: dict[int, Rollout] = {}
    try:
        while len(results) < len(jobs):
            try:
                i, r = out.get(timeout=10)
                results[i] = r
            except queue.Empty:
                if any(proc.exitcode not in (None, 0) for proc in procs):
                    raise RuntimeError("an eval worker died; see its simulator log") from None
    finally:
        for proc in procs:
            proc.join(timeout=120)
            if proc.is_alive():
                proc.terminate()
    return [results[i] for i in range(len(jobs))]
