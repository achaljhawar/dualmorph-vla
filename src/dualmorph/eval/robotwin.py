"""RoboTwin evaluator (01 §7.7). The simulator runs in the RoboTwin env (tools/robotwin_sim_server.py);
the policy runs here. Day-0 fixes and our contracts:

- the OptiX denoiser (ROBOTWIN_RT_DENOISER): SAPIEN's OIDN fails silently on GB10;
- ray-tracing sample count ROBOTWIN_RT_SPP (Gold Standard: 16 spp at path_depth=8, passing RENDER_PARITY_MAE);
- the cameras' near plane ROBOTWIN_CAMERA_NEAR: SAPIEN 3.0.3's 0.1 m clips the gripper out of the wrist views;
- eval seeds and instructions are frozen once, expert-filtered on the Spark (reports/robotwin_eval_seeds),
  so every condition faces the same scenes with the same words;
- every rollout records seed, instruction and executed actions, and replays exactly;
- evaluate_batched runs several simulator processes against one shared GPU policy.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import multiprocessing as mp
import os
import queue
import signal
import subprocess
import tempfile
import time
from collections import defaultdict, deque
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from multiprocessing.connection import Connection, Listener, wait
from multiprocessing.queues import Queue
from pathlib import Path
from typing import Any

import numpy as np

from dualmorph.config import (
    EMBODIMENTS,
    EVAL_EPISODES_PER_TASK,
    ROBOTWIN_CAMERA_NEAR,
    ROBOTWIN_RT_DENOISER,
    ROBOTWIN_RT_SPP,
    ROBOTWIN_TASKS,
)
from dualmorph.eval import wire
from dualmorph.eval.policy import BatchPolicy, Obs, Policy
from dualmorph.eval.store import save_rollout
from dualmorph.rng import Stream, make_stream

ROOT = Path(__file__).resolve().parents[3]
SEEDS = ROOT / "reports" / "robotwin_eval_seeds"
SIM_TIMEOUT_S = 300.0  # longest silence allowed: a task load or a 13-action chunk takes seconds


def eval_episodes(task: str, n: int | None = None) -> list[tuple[int, str]]:
    """The frozen (seed, instruction) list of one task, in order (optionally sliced to first n)."""
    d = json.loads((SEEDS / f"{task}.json").read_text())
    eps = [(a["seed"], a["instruction"]) for a in d["admitted"]]
    return eps if n is None else eps[:n]


def default_eval_schedule(
    tasks: Sequence[str] = ROBOTWIN_TASKS, n_episodes: int = EVAL_EPISODES_PER_TASK
) -> list[tuple[str, int]]:
    """Gold Standard paired episode schedule (01a §6): first `n_episodes` frozen seeds per task."""
    return [(task, k) for task in tasks for k in range(n_episodes)]


class RoboTwinSim:
    """A RoboTwin simulator process. Use as a context manager. One that cannot start, dies or stays silent
    for `timeout` seconds raises, with the end of its log, and closing it always ends its processes."""

    timeout = SIM_TIMEOUT_S

    def __init__(self, spp: int = ROBOTWIN_RT_SPP) -> None:
        self.spp = spp

    def _command(self, address: str) -> str:
        return (
            f". {ROOT}/tools/robotwin_env.sh && cd {ROOT}/third_party/RoboTwin && "
            f"RT_DENOISER={ROBOTWIN_RT_DENOISER} RT_SPP={self.spp} RT_NEAR={ROBOTWIN_CAMERA_NEAR} "
            f"exec {ROOT}/envs/robotwin/bin/python -W ignore "
            f"{ROOT}/tools/robotwin_sim_server.py {address}"
        )

    def __enter__(self) -> RoboTwinSim:
        self._dir = tempfile.TemporaryDirectory()
        address = os.path.join(self._dir.name, "sim.sock")
        self._log_path = Path(self._dir.name) / "sim.log"
        self._log = self._log_path.open("w")
        self._conn: Any = None
        listener = Listener(address, family="AF_UNIX")
        # Its own process group, so that closing also ends what bash started. If this process is killed and
        # cannot close it, the kernel kills bash, or rather the simulator that bash execs into.
        self._proc = subprocess.Popen(
            ["setpriv", "--pdeathsig", "KILL", "bash", "-c", self._command(address)],
            stdout=self._log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        try:
            sock: Any = getattr(listener, "_listener")._socket  # noqa: B009  (Listener.accept takes no timeout)
            deadline = time.monotonic() + self.timeout
            while not wait([sock], timeout=0.5):
                if self._proc.poll() is not None:
                    raise RuntimeError(f"a RoboTwin simulator could not start:\n{self._log_tail()}")
                if time.monotonic() > deadline:
                    raise TimeoutError(f"a RoboTwin simulator did not start:\n{self._log_tail()}")
            self._conn = listener.accept()
        except BaseException:
            self.close(clean=False)
            raise
        finally:
            with contextlib.suppress(FileNotFoundError):  # close() has already removed the socket
                listener.close()
        return self

    def __exit__(self, exc_type: Any, *exc: Any) -> None:
        self.close(clean=exc_type is None)

    def close(self, clean: bool) -> None:
        """clean: let the simulator shut itself down first. Either way its processes are gone afterwards."""
        if clean:
            with contextlib.suppress(OSError, EOFError, subprocess.TimeoutExpired):
                wire.send(self._conn, {"cmd": "close"})
                if self._conn.poll(10):
                    wire.recv(self._conn)
                self._proc.wait(timeout=20)
        with contextlib.suppress(ProcessLookupError):
            os.killpg(self._proc.pid, signal.SIGKILL)
        self._proc.wait(timeout=20)
        if self._conn is not None:
            self._conn.close()
        self._log.close()
        self._dir.cleanup()

    def _log_tail(self) -> str:
        return "\n".join(self._log_path.read_text(errors="replace").splitlines()[-20:])

    def _recv(self) -> dict:
        if not self._conn.poll(self.timeout):
            raise TimeoutError(f"a RoboTwin simulator was silent for {self.timeout:.0f} s:\n{self._log_tail()}")
        try:
            return wire.recv(self._conn)
        except (EOFError, OSError) as e:
            raise RuntimeError(f"a RoboTwin simulator died:\n{self._log_tail()}") from e

    def _call(self, msg: dict) -> dict:
        wire.send(self._conn, msg)
        return self._recv()

    def send_reset(self, task: str, seed: int, k: int, instruction: str) -> None:
        wire.send(self._conn, {"cmd": "reset", "task": task, "seed": seed, "k": k, "instruction": instruction})

    def send_step(self, actions: np.ndarray) -> None:
        wire.send(self._conn, {"cmd": "step", "actions": np.asarray(actions, dtype=np.float64)})

    def recv(self) -> dict:
        return self._recv()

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


def _group_by_task(jobs: Sequence[tuple[int, tuple[str, int]]]) -> list[tuple[int, tuple[str, int]]]:
    """Order jobs so each worker stays on the same task across consecutive episodes (Lever 06c)."""
    buckets: dict[str, list[tuple[int, tuple[str, int]]]] = defaultdict(list)
    for item in jobs:
        buckets[item[1][0]].append(item)
    ordered: list[tuple[int, tuple[str, int]]] = []
    for task in sorted(buckets):
        ordered.extend(buckets[task])
    return ordered


def _worker(make_policy: Callable[[], Policy], jobs: list[tuple[int, tuple[str, int]]], spp: int, out: Queue) -> None:
    policy = make_policy()
    with RoboTwinSim(spp=spp) as sim:
        for i, (task, k) in jobs:
            out.put((i, rollout(policy, sim, task, k)))


def evaluate(
    make_policy: Callable[[], Policy],
    episodes: Sequence[tuple[str, int]],
    workers: int = 1,
    spp: int = ROBOTWIN_RT_SPP,
) -> list[Rollout]:
    """Roll out (task, k) episodes of the frozen eval lists over `workers` simulator processes, each with
    its own policy from make_policy (picklable; workers are spawned). Episodes are grouped by task per
    worker to minimise scene reloads; results come back in the exact order of `episodes`."""
    jobs = list(enumerate(episodes))
    if workers == 1:
        policy = make_policy()
        with RoboTwinSim(spp=spp) as sim:
            res = {i: rollout(policy, sim, task, k) for i, (task, k) in _group_by_task(jobs)}
            return [res[i] for i in range(len(jobs))]
    ctx = mp.get_context("spawn")
    out: Queue = ctx.Queue()
    grouped = _group_by_task(jobs)
    buckets: list[list[tuple[int, tuple[str, int]]]] = [[] for _ in range(workers)]
    for idx, item in enumerate(grouped):
        buckets[idx % workers].append(item)
    procs = [ctx.Process(target=_worker, args=(make_policy, b, spp, out)) for b in buckets if b]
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


@dataclass
class _ActiveEp:
    idx: int
    task: str
    k: int
    seed: int
    instruction: str
    stream: Stream
    executed: list[np.ndarray]
    last_steps: int
    asked: float  # time.monotonic() of the last message to its simulator
    pending_chunk: np.ndarray | None = None


class _EpisodeQueue:
    """Hands out episodes, keeping a simulator on its task while that task has any left: a task switch
    costs seconds of scene loading."""

    def __init__(self, jobs: Sequence[tuple[int, tuple[str, int]]]) -> None:
        self._left: dict[str, deque[tuple[int, int]]] = defaultdict(deque)
        for idx, (task, k) in jobs:
            self._left[task].append((idx, k))

    def take(self, task: str | None) -> tuple[int, str, int] | None:
        if task is None or not self._left.get(task):
            task = max(self._left, key=lambda t: len(self._left[t]), default=None)
        if task is None or not self._left[task]:
            return None
        idx, k = self._left[task].popleft()
        return idx, task, k


def evaluate_batched(
    policy: BatchPolicy,
    episodes: Sequence[tuple[str, int]],
    workers: int = 8,
    spp: int = ROBOTWIN_RT_SPP,
    save_dir: Path | None = None,
) -> list[Rollout]:
    """Roll out (task, k) episodes over `workers` simulator processes sharing one policy on the GPU. Each
    episode draws its noise from its own stream, so rollouts do not depend on `workers` or on timing.

    save_dir holds one evaluation of one checkpoint: every finished rollout is saved there, and a rerun
    skips those. A simulator that has visited many tasks holds ~11 GB, so 12 do not fit on the Spark."""
    results: dict[int, Rollout] = {}
    jobs = []

    def path_of(task: str, k: int) -> Path | None:
        return None if save_dir is None else save_dir / f"{task}_{k:03d}.npz"

    for idx, (task, k) in enumerate(episodes):
        path = path_of(task, k)
        if path is not None and path.exists():
            results[idx] = Rollout.load(path)
        else:
            jobs.append((idx, (task, k)))
    episode_queue = _EpisodeQueue(jobs)
    lists = {task: eval_episodes(task) for task in {task for _, (task, _) in jobs}}
    sims: list[RoboTwinSim] = []
    active: dict[int, _ActiveEp] = {}

    def launch(slot: int, task: str | None) -> None:
        nxt = episode_queue.take(task)
        if nxt is None:
            active.pop(slot, None)
            return
        idx, task, k = nxt
        seed, instruction = lists[task][k]
        active[slot] = _ActiveEp(idx, task, k, seed, instruction, make_stream(seed, "aloha"), [], 0, time.monotonic())
        sims[slot].send_reset(task, seed, k, instruction)

    def finish(slot: int, m: dict[str, Any]) -> None:
        ep = active[slot]
        actions = np.asarray(ep.executed).reshape(-1, 14)
        r = Rollout(ep.task, ep.k, ep.seed, ep.instruction, actions, bool(m["success"]), _digest(m))
        path = path_of(ep.task, ep.k)
        if path is not None:
            save_rollout(r, path)
        results[ep.idx] = r
        launch(slot, ep.task)

    clean = False
    try:
        for slot in range(min(workers, len(jobs))):
            sims.append(RoboTwinSim(spp=spp).__enter__())
            launch(slot, None)
        conn_to_slot = {s._conn: slot for slot, s in enumerate(sims)}
        while active:
            ready = wait([sims[slot]._conn for slot in active], timeout=min(30.0, RoboTwinSim.timeout))
            now = time.monotonic()
            for slot, ep in active.items():  # a dead simulator's connection is ready, and recv raises
                if sims[slot]._conn not in ready and now - ep.asked > sims[slot].timeout:
                    raise TimeoutError(f"the simulator hung in {ep.task}/{ep.k}:\n{sims[slot]._log_tail()}")
            waiting: list[tuple[int, dict[str, Any]]] = []
            for conn in ready:
                assert isinstance(conn, Connection)
                slot = conn_to_slot[conn]
                ep = active[slot]
                m = sims[slot].recv()
                if ep.pending_chunk is not None:
                    ep.executed.extend(ep.pending_chunk[: int(m["steps"]) - ep.last_steps])
                    ep.pending_chunk = None
                ep.last_steps = int(m["steps"])
                if m["done"]:
                    finish(slot, m)
                else:
                    waiting.append((slot, m))
            if not waiting:
                continue
            chunks = policy.act_batch(
                [to_obs(m, active[slot].instruction) for slot, m in waiting],
                [active[slot].stream for slot, _ in waiting],
            )
            for (slot, m), chunk in zip(waiting, chunks, strict=True):
                if len(chunk) == 0:  # a policy that stops acting
                    finish(slot, m)
                else:
                    active[slot].pending_chunk = out = np.asarray(chunk, dtype=np.float64)
                    active[slot].asked = time.monotonic()
                    sims[slot].send_step(out)
        clean = True
    finally:
        for s in sims:
            s.close(clean=clean)
    return [results[i] for i in range(len(episodes))]
