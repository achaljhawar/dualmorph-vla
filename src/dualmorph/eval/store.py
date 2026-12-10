"""Finished rollouts on disk, one file each, so an interrupted evaluation resumes where it stopped."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Protocol, runtime_checkable


@runtime_checkable  # the test suite runs beartype over dualmorph, which isinstance-checks it
class Savable(Protocol):
    def save(self, path: Path) -> None: ...


def save_rollout(rollout: Savable, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.npz")
    rollout.save(tmp)
    with tmp.open("rb") as f:
        os.fsync(f.fileno())
    os.replace(tmp, path)  # atomic: a crash never leaves half a rollout to resume from
