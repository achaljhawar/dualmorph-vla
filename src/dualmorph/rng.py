"""The only source of randomness in src/ (enforced by tools/semgrep/rng.yml).

Each embodiment gets an independent stream derived from (seed, embodiment), so a unified run's
Franka stream draws exactly the same (A_0, tau) sequence as specialist S_F's, whatever ALOHA does.
Diagnostics get their own stream so they never advance the training streams (01 §7.6).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

# "<e>" draws flow noise; "<e>_data" orders that embodiment's training frames.
_STREAM_IDS = {"franka": 1, "aloha": 2, "franka_data": 11, "aloha_data": 12, "diag": 99, "init": 7}
TAU_BETA = (1.5, 1.0)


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
    """A_0 ~ N(0, I) of shape (batch, horizon, dim) and tau ~ Beta(1.5, 1.0) of shape (batch,), on CPU."""
    a0 = torch.randn((batch, horizon, dim), generator=stream.torch)
    tau = torch.from_numpy(stream.np.beta(*TAU_BETA, size=batch)).float()
    return a0, tau
