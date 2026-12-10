"""The only source of randomness in src/ (enforced by tools/semgrep/rng.yml).

Each embodiment gets an independent stream derived from (seed, embodiment), so a unified run's
Franka stream draws exactly the same (A_0, tau) sequence as specialist S_F's, whatever ALOHA does.
Diagnostics get their own stream so they never advance the training streams (01 §7.6).
"""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import torch

# "<e>" draws flow noise; "<e>_data" orders that embodiment's training frames; "<e>_init" initialises
# that embodiment's expert modules; "init" initialises shared expert modules (U-shared trunk).
# "<e>_diag" orders the H4 diagnostic batches and "diag" draws their flow noise (01 §7.6).
# "openloop" draws the K fixed noise draws of the open-loop error, one per (draw, frame) (01a §5-§6).
# "bootstrap" resamples episodes for a checkpoint's success interval (01a §6).
_STREAM_IDS = {
    "franka": 1,
    "aloha": 2,
    "franka_data": 11,
    "aloha_data": 12,
    "franka_init": 21,
    "aloha_init": 22,
    "franka_diag": 31,
    "aloha_diag": 32,
    "diag": 99,
    "openloop": 41,
    "bootstrap": 51,
    "init": 7,
}
# pi0 / SmolVLA: t ~ 0.999 * Beta(1.5, 1) + 0.001 with noise at t = 1, which weights the noisy end.
# We put noise at tau = 0, so tau = 1 - t (checked against LeRobot in tests/test_reference.py).
TAU_BETA = (1.5, 1.0)
TAU_SCALE, TAU_OFFSET = 0.999, 0.001


@dataclass
class Stream:
    name: str
    torch: torch.Generator
    np: np.random.Generator


def make_stream(seed: int, name: str) -> Stream:
    ss = np.random.SeedSequence([seed, _STREAM_IDS[name]])
    g = torch.Generator(device="cpu")
    g.manual_seed(int(ss.generate_state(1, dtype=np.uint64)[0] & ((1 << 63) - 1)))
    return Stream(name=name, torch=g, np=np.random.default_rng(ss.spawn(1)[0]))


def make_streams(seed: int, names: tuple[str, ...]) -> dict[str, Stream]:
    return {n: make_stream(seed, n) for n in names}


def sample_flow_noise(stream: Stream, batch: int, horizon: int, dim: int) -> tuple[torch.Tensor, torch.Tensor]:
    """A_0 ~ N(0, I) of shape (batch, horizon, dim) and tau = 1 - (0.999 Beta(1.5, 1) + 0.001), on CPU."""
    a0 = torch.randn((batch, horizon, dim), generator=stream.torch)
    t = stream.np.beta(*TAU_BETA, size=batch) * TAU_SCALE + TAU_OFFSET
    tau = torch.from_numpy(1.0 - t).float()
    return a0, tau


def openloop_noise(seed: int, draw: int, frame_keys: Sequence[str], horizon: int, dim: int) -> torch.Tensor:
    """A_0 of shape (len(frame_keys), horizon, dim), on CPU. Each frame's draw is keyed by its own ID
    ("<task>/<episode>/<t>"), so it is the same whatever batch or order the frame comes in, and the
    same for dataset and Spark renders of that frame."""
    rows = []
    for key in frame_keys:
        h = int.from_bytes(hashlib.sha256(key.encode()).digest()[:8], "little")
        ss = np.random.SeedSequence([seed, _STREAM_IDS["openloop"], draw, h])
        g = torch.Generator(device="cpu")
        g.manual_seed(int(ss.generate_state(1, dtype=np.uint64)[0] & ((1 << 63) - 1)))
        rows.append(torch.randn((horizon, dim), generator=g))
    return torch.stack(rows)
