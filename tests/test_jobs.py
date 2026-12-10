"""Unattended commands: retried, logged, and never left running."""

import sys
import time

import pytest

from dualmorph import jobs
from dualmorph.jobs import run_job

FAIL_TWICE = """
import sys, pathlib
p = pathlib.Path(sys.argv[1]); n = len(p.read_text()) if p.exists() else 0
p.write_text("x" * (n + 1)); print("try", n)
sys.exit(0 if n == 2 else 1)
"""


@pytest.fixture(autouse=True)
def _fast(monkeypatch):
    monkeypatch.setattr(jobs, "PAUSE_S", 0.0)
    monkeypatch.setattr(jobs, "POLL_S", 0.05)


def test_a_failing_command_is_retried_and_logged(tmp_path):
    log = tmp_path / "logs/x.log"
    assert run_job([sys.executable, "-c", FAIL_TWICE, str(tmp_path / "n")], log)
    text = log.read_text()
    assert all(f"try {i}" in text for i in range(3)) and "attempt 2 of 3 failed: 1" in text
    assert not run_job([sys.executable, "-c", "raise SystemExit(3)"], log)


def test_a_command_is_stopped_before_the_machine_runs_out_of_memory(tmp_path, monkeypatch):
    monkeypatch.setattr(jobs, "available_gb", lambda: 4.0)
    start = time.monotonic()
    assert not run_job([sys.executable, "-c", "import time; time.sleep(60)"], tmp_path / "x.log")
    assert time.monotonic() - start < 30 and "out of memory" in (tmp_path / "x.log").read_text()


def test_commands_do_not_depend_on_the_model_hub(tmp_path):
    check = "import os; raise SystemExit(os.environ.get('HF_HUB_OFFLINE') != '1')"
    assert run_job([sys.executable, "-c", check], tmp_path / "x.log")
