"""LIBERO evaluator (01 §7.7). Wraps LeRobot's LiberoEnv with the Day-0 fixes and our contracts:

- renders at the training frame size EMBODIMENTS["franka"].image_hw (LeRobot's default 360 cost 6 points);
- observations come in the training orientation (rot180, via LeRobot's canonical_observation);
- the start state is a pure function of (suite, task, init id), so every condition faces the same scenes;
- Lever 08: skips discarded intra-chunk camera renders (`pop_cam_obs`), reuses per-task envs with
  `hard_reset=True`, and supports `spawn` parallel workers (same states and, up to renderer noise, same pixels).
"""

from __future__ import annotations

import os

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("PYOPENGL_PLATFORM", "egl")

import hashlib  # noqa: E402
import multiprocessing as mp  # noqa: E402
import queue  # noqa: E402
import time  # noqa: E402
from collections import defaultdict  # noqa: E402
from collections.abc import Callable, Sequence  # noqa: E402
from dataclasses import dataclass  # noqa: E402
from multiprocessing.connection import Connection, wait  # noqa: E402
from multiprocessing.queues import Queue  # noqa: E402
from pathlib import Path  # noqa: E402
from typing import Any  # noqa: E402

import numpy as np  # noqa: E402
from lerobot.sim.integrations.libero import LiberoEnv, canonical_observation  # noqa: E402
from libero.libero import benchmark  # noqa: E402

from dualmorph.config import EMBODIMENTS  # noqa: E402
from dualmorph.eval.policy import BatchPolicy, Obs, Policy  # noqa: E402
from dualmorph.eval.store import save_rollout  # noqa: E402
from dualmorph.rng import Stream, make_stream  # noqa: E402

WORKER_TIMEOUT_S = 300.0  # longest silence allowed from a batched worker: a scene load takes seconds


def make_env(suite: str, task_id: int, init_state_id: int, episode_length: int | None = None) -> LiberoEnv:
    h, w = EMBODIMENTS["franka"].image_hw
    return LiberoEnv(
        benchmark.get_benchmark_dict()[suite](),
        task_id,
        suite,
        obs_type="pixels_agent_pos",
        observation_height=h,
        observation_width=w,
        init_states=True,
        episode_index=init_state_id,
        episode_length=episode_length,
    )


def _sim_state(env: LiberoEnv) -> np.ndarray:
    assert env._env is not None
    return np.asarray(env._env.sim.get_state().flatten())


def start_state(suite: str, task_id: int, init_state_id: int) -> np.ndarray:
    """The full MuJoCo state an episode starts from, after LIBERO's settle steps."""
    env = make_env(suite, task_id, init_state_id)
    try:
        env.reset(seed=init_state_id)
        return _sim_state(env)
    finally:
        env.close()


@dataclass(frozen=True)
class Rollout:
    """Everything needed to replay an episode exactly, plus its outcome."""

    suite: str
    task_id: int
    init_state_id: int
    episode_length: int | None
    actions: np.ndarray  # (N, 7) as executed
    success: bool
    final_state_digest: str  # sha256 of the final MuJoCo state

    def save(self, path: Path) -> None:
        arrays: dict[str, Any] = {k: np.asarray(v if v is not None else -1) for k, v in self.__dict__.items()}
        np.savez(path, **arrays)

    @classmethod
    def load(cls, path: Path) -> Rollout:
        d = np.load(path)
        length = int(d["episode_length"])
        return cls(
            str(d["suite"]),
            int(d["task_id"]),
            int(d["init_state_id"]),
            None if length < 0 else length,
            d["actions"],
            bool(d["success"]),
            str(d["final_state_digest"]),
        )


def episode_seed(suite: str, task_id: int, init_state_id: int) -> int:
    """The policy-side seed of one episode: a pure function of the episode, never of the condition."""
    return int(hashlib.sha256(f"{suite}/{task_id}/{init_state_id}".encode()).hexdigest()[:8], 16)


def _obs(raw: dict, instruction: str) -> Obs:
    c = canonical_observation(raw)  # rot180 into the training orientation + 8-D state
    cams = EMBODIMENTS["franka"].camera_keys
    return Obs(tuple(np.asarray(c[k]) for k in cams), np.asarray(c["observation.state"]), instruction)


def _digest(env: LiberoEnv) -> str:
    return hashlib.sha256(_sim_state(env).tobytes()).hexdigest()


def _run(
    env: LiberoEnv,
    suite: str,
    task_id: int,
    init_state_id: int,
    length: int | None,
    next_actions: Callable[[dict, int], np.ndarray],
    *,
    reuse: bool = False,
) -> Rollout:
    if reuse:
        env.init_state_id = init_state_id
        if env._env is not None:
            env._env.env.hard_reset = True  # keeps EGL context alive while cleanly resetting MuJoCo state
    raw, _ = env.reset(seed=init_state_id)
    assert env._env is not None
    inner = env._env.env
    obs_map = getattr(inner, "_observables", None)
    saved_cam = {k: v for k, v in obs_map.items() if "image" in k} if isinstance(obs_map, dict) else {}
    executed: list[np.ndarray] = []
    success = False
    try:
        while len(executed) < env._max_episode_steps and not success:
            chunk = np.asarray(next_actions(raw, len(executed)))
            if len(chunk) == 0:  # a policy that stops acting, or a replay out of actions
                break
            n_chunk = len(chunk)
            for idx_a, a in enumerate(chunk):
                is_last = (idx_a == n_chunk - 1) or (len(executed) + 1 == env._max_episode_steps)
                if not is_last and saved_cam and isinstance(obs_map, dict):
                    # Lever 08: skip discarded intra-chunk EGL camera renders (byte-identical on chunk boundary).
                    for k in saved_cam:
                        obs_map.pop(k, None)
                    _, _, done, _ = env._env.step(np.asarray(a, dtype=np.float64))
                    executed.append(a)
                    is_success = bool(env._env.check_success())
                    success = is_success
                    if done or is_success:
                        break
                else:
                    if saved_cam and isinstance(obs_map, dict):
                        obs_map.update(saved_cam)
                    raw, _, terminated, _, info = env.step(np.asarray(a, dtype=np.float64))
                    executed.append(a)
                    success = bool(info["is_success"])
                    if terminated or len(executed) == env._max_episode_steps:
                        break
    finally:
        if saved_cam and isinstance(obs_map, dict):
            obs_map.update(saved_cam)
    return Rollout(suite, task_id, init_state_id, length, np.asarray(executed), success, _digest(env))


def rollout(policy: Policy, suite: str, task_id: int, init_state_id: int, episode_length: int | None = None) -> Rollout:
    env = make_env(suite, task_id, init_state_id, episode_length)
    try:
        policy.reset(episode_seed(suite, task_id, init_state_id))
        return _run(
            env,
            suite,
            task_id,
            init_state_id,
            episode_length,
            lambda raw, _: policy.act(_obs(raw, env.task_description)),
        )
    finally:
        env.close()


def replay(r: Rollout) -> Rollout:
    """Re-execute r.actions open loop from the same start state."""
    env = make_env(r.suite, r.task_id, r.init_state_id, r.episode_length)
    try:
        return _run(env, r.suite, r.task_id, r.init_state_id, r.episode_length, lambda _, t: r.actions[t:])
    finally:
        env.close()


def _group_by_task(jobs: Sequence[tuple[int, tuple[str, int, int]]]) -> list[tuple[int, tuple[str, int, int]]]:
    """Order jobs so consecutive episodes share (suite, task_id) to maximise hard_reset=True reuse."""
    buckets: dict[tuple[str, int], list[tuple[int, tuple[str, int, int]]]] = defaultdict(list)
    for item in jobs:
        _, (suite, task_id, _) = item
        buckets[(suite, task_id)].append(item)
    ordered: list[tuple[int, tuple[str, int, int]]] = []
    for key in sorted(buckets):
        ordered.extend(buckets[key])
    return ordered


def _run_jobs_serial(
    policy: Policy, jobs: Sequence[tuple[int, tuple[str, int, int]]], episode_length: int | None
) -> list[tuple[int, Rollout]]:
    env: LiberoEnv | None = None
    cur_key: tuple[str, int] | None = None
    done: list[tuple[int, Rollout]] = []
    try:
        for i, (suite, task_id, init_state_id) in _group_by_task(jobs):
            key = (suite, task_id)
            reused = env is not None and key == cur_key
            if not reused:
                if env is not None:
                    env.close()
                env = make_env(suite, task_id, init_state_id, episode_length)
                cur_key = key
            assert env is not None
            policy.reset(episode_seed(suite, task_id, init_state_id))
            r = _run(
                env,
                suite,
                task_id,
                init_state_id,
                episode_length,
                lambda raw, _, e=env: policy.act(_obs(raw, e.task_description)),
                reuse=reused,
            )
            done.append((i, r))
    finally:
        if env is not None:
            env.close()
    return done


def _worker(
    make_policy: Callable[[], Policy],
    jobs: list[tuple[int, tuple[str, int, int]]],
    episode_length: int | None,
    out: Queue,
) -> None:
    policy = make_policy()
    for item in _run_jobs_serial(policy, jobs, episode_length):
        out.put(item)


def evaluate(
    make_policy: Callable[[], Policy],
    episodes: Sequence[tuple[str, int, int]],
    workers: int = 1,
    episode_length: int | None = None,
) -> list[Rollout]:
    """Evaluate (suite, task_id, init_state_id) episodes with hard_reset=True env reuse, pop_cam_obs,
    and `spawn` parallel workers (100% byte-identical to fresh single-env rollout)."""
    jobs = list(enumerate(episodes))
    if workers == 1:
        results = dict(_run_jobs_serial(make_policy(), jobs, episode_length))
        return [results[i] for i in range(len(jobs))]
    ctx = mp.get_context("spawn")
    out: Queue = ctx.Queue()
    # Distribute task-grouped jobs across workers to maximise per-worker env reuse.
    grouped = _group_by_task(jobs)
    buckets: list[list[tuple[int, tuple[str, int, int]]]] = [[] for _ in range(workers)]
    for idx, item in enumerate(grouped):
        buckets[idx % workers].append(item)
    procs = [ctx.Process(target=_worker, args=(make_policy, b, episode_length, out)) for b in buckets if b]
    for proc in procs:
        proc.start()
    results_map: dict[int, Rollout] = {}
    try:
        while len(results_map) < len(jobs):
            try:
                i, r = out.get(timeout=10)
                results_map[i] = r
            except queue.Empty:
                if any(proc.exitcode not in (None, 0) for proc in procs):
                    raise RuntimeError("a LIBERO eval worker died") from None
    finally:
        for proc in procs:
            proc.join(timeout=120)
            if proc.is_alive():
                proc.terminate()
    return [results_map[i] for i in range(len(jobs))]


def _batched_sim_worker(
    jobs: list[tuple[int, tuple[str, int, int]]],
    episode_length: int | None,
    conn: Connection,
) -> None:
    """CPU/EGL-only sim worker for evaluate_batched: sends chunk-boundary Obs over a Pipe."""
    env: LiberoEnv | None = None
    cur_key: tuple[str, int] | None = None
    try:
        for i, (suite, task_id, init_state_id) in _group_by_task(jobs):
            key = (suite, task_id)
            reused = env is not None and key == cur_key
            if not reused:
                if env is not None:
                    env.close()
                env = make_env(suite, task_id, init_state_id, episode_length)
                cur_key = key
            assert env is not None
            seed = episode_seed(suite, task_id, init_state_id)
            conn.send(("start", i, seed))

            def _remote_act(raw: dict, _t: int, e: LiberoEnv = env) -> np.ndarray:
                conn.send(("obs", _obs(raw, e.task_description)))
                return conn.recv()

            r = _run(env, suite, task_id, init_state_id, episode_length, _remote_act, reuse=reused)
            conn.send(("done", i, r))
        conn.send(("exit", None, None))
    finally:
        if env is not None:
            env.close()
        conn.close()


def evaluate_batched(
    policy: BatchPolicy,
    episodes: Sequence[tuple[str, int, int]],
    workers: int = 12,
    episode_length: int | None = None,
    save_dir: Path | None = None,
) -> list[Rollout]:
    """Multiplex `workers` CPU/EGL LIBERO workers onto one shared GPU policy. Each episode draws its noise
    from its own stream, so rollouts do not depend on `workers` or on timing.

    save_dir holds one evaluation of one checkpoint: every finished rollout is saved there, and a rerun
    skips those."""
    results: dict[int, Rollout] = {}
    jobs = []

    def path_of(suite: str, task_id: int, init_state_id: int) -> Path | None:
        return None if save_dir is None else save_dir / f"{suite}_{task_id}_{init_state_id:03d}.npz"

    for idx, episode in enumerate(episodes):
        path = path_of(*episode)
        if path is not None and path.exists():
            results[idx] = Rollout.load(path)
        else:
            jobs.append((idx, episode))
    grouped = _group_by_task(jobs)
    n_workers = min(workers, len(grouped))
    buckets: list[list[tuple[int, tuple[str, int, int]]]] = [[] for _ in range(n_workers)]
    for idx, item in enumerate(grouped):
        buckets[idx % n_workers].append(item)

    ctx = mp.get_context("spawn")
    conns: list[Connection] = []
    procs: list[Any] = []
    for b in buckets:
        parent_c, child_c = ctx.Pipe()
        p = ctx.Process(target=_batched_sim_worker, args=(b, episode_length, child_c))
        p.start()
        child_c.close()
        conns.append(parent_c)
        procs.append(p)

    streams: dict[Connection, Stream] = {}
    active: set[Connection] = set(conns)
    asked = dict.fromkeys(conns, time.monotonic())  # when we last had news of, or sent word to, each worker
    clean = False
    try:
        while active:
            ready = wait(list(active), timeout=min(10.0, WORKER_TIMEOUT_S))
            now = time.monotonic()
            if any(c not in ready and now - asked[c] > WORKER_TIMEOUT_S for c in active):
                raise TimeoutError(f"a batched LIBERO eval worker was silent for {WORKER_TIMEOUT_S:.0f} s")
            pending_conns: list[Connection] = []
            pending_obs: list[Obs] = []
            pending_streams: list[Stream] = []
            for c in ready:
                assert isinstance(c, Connection)
                asked[c] = now
                # Drain what has already arrived; never wait here, or one worker's reset stalls them all.
                while True:
                    try:
                        msg = c.recv()
                    except EOFError:
                        raise RuntimeError("a batched LIBERO eval worker died") from None
                    tag = msg[0]
                    if tag == "start":
                        streams[c] = make_stream(int(msg[2]), "franka")
                    elif tag == "obs":
                        pending_conns.append(c)
                        pending_obs.append(msg[1])
                        pending_streams.append(streams[c])
                        break
                    elif tag == "done":
                        r = msg[2]
                        path = path_of(r.suite, r.task_id, r.init_state_id)
                        if path is not None:
                            save_rollout(r, path)
                        results[int(msg[1])] = r
                    elif tag == "exit":
                        active.discard(c)
                        c.close()
                        break
                    if not c.poll():
                        break
            if pending_obs:
                chunks = policy.act_batch(pending_obs, pending_streams)
                for c, chunk in zip(pending_conns, chunks, strict=True):
                    asked[c] = time.monotonic()
                    c.send(chunk)
        clean = True
    finally:
        for c in list(active):
            c.close()
        for p in procs:
            if clean:
                p.join(timeout=30)
            p.kill()
            p.join(timeout=30)
    return [results[i] for i in range(len(episodes))]
