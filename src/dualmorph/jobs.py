"""Run the pipeline's commands unattended: one at a time, retried, and stopped before the machine runs out
of memory. Every command is resumable, so a retry continues where the last attempt stopped."""

from __future__ import annotations

import contextlib
import os
import signal
import subprocess
import sys
import time
from collections.abc import Sequence
from datetime import datetime
from pathlib import Path

from dualmorph.config import TrainConfig

ATTEMPTS = 3
PAUSE_S = 60.0  # between attempts
POLL_S = 2.0
MIN_AVAILABLE_GB = 10.0  # an evaluation once took all 121 GB and the Spark went down with it


def available_gb() -> float:
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith("MemAvailable"):
            return int(line.split()[1]) / 1e6
    raise RuntimeError("no MemAvailable in /proc/meminfo")


def _attempt(cmd: Sequence[str], log: Path) -> int | str:
    """The exit code, or why the command was stopped. Nothing it started is left running."""
    with log.open("a") as out:
        out.write(f"\n=== {datetime.now():%Y-%m-%d %H:%M:%S} {' '.join(cmd)}\n")
        out.flush()
        env = {**os.environ, "HF_HUB_OFFLINE": "1"}  # all is cached; the hub being down must not matter
        proc = subprocess.Popen(cmd, stdout=out, stderr=subprocess.STDOUT, start_new_session=True, env=env)
        try:
            while proc.poll() is None:
                if available_gb() < MIN_AVAILABLE_GB:
                    return "out of memory"
                with contextlib.suppress(subprocess.TimeoutExpired):
                    proc.wait(timeout=POLL_S)
            return proc.returncode
        finally:  # RoboTwin simulators lead their own sessions; the kernel kills them with the evaluator
            for sig in (signal.SIGTERM, signal.SIGKILL):
                with contextlib.suppress(ProcessLookupError):
                    os.killpg(proc.pid, sig)
                with contextlib.suppress(subprocess.TimeoutExpired):
                    proc.wait(timeout=30)


def run_job(cmd: Sequence[str], log: Path) -> bool:
    """True once cmd exits 0, False after ATTEMPTS failures."""
    log.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(1, ATTEMPTS + 1):
        if (status := _attempt(cmd, log)) == 0:
            return True
        with log.open("a") as out:
            out.write(f"=== attempt {attempt} of {ATTEMPTS} failed: {status}\n")
        if attempt < ATTEMPTS:
            time.sleep(PAUSE_S)
    return False


def train_job(cfg: TrainConfig, root: Path, branch_from: Path | None = None) -> bool:
    path = root / "runs" / "configs" / f"{cfg.name}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(cfg.model_dump_json(indent=1))  # JSON is YAML
    cmd = [sys.executable, "-m", "dualmorph.train", str(path), "--resume", "--runs", str(root / "runs")]
    if branch_from is not None:
        cmd += ["--branch-from", str(branch_from)]
    return run_job(cmd, root / "evals" / "logs" / f"{cfg.name}.train.log")


def eval_job(ckpt: Path, out: Path, *, euler_steps: int, episodes: int, only: str | None = None) -> bool:
    cmd = [sys.executable, "-m", "dualmorph.eval.checkpoint", str(ckpt), str(out)]
    cmd += ["--euler-steps", str(euler_steps), "--episodes", str(episodes)]
    if only:
        cmd += ["--only", only]
    evals = out.parent.parent
    return run_job(cmd, evals / "logs" / f"{out.parent.name}.eval.log")
