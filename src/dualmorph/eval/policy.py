"""What every evaluator hands a policy, and what it expects back, plus compiled batched inference."""

from __future__ import annotations

import copy
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable

import numpy as np
import torch
from torch import Tensor

from dualmorph.config import EMBODIMENTS, H_MAX, MAX_INSTRUCTION_TOKENS_BY_EMB, Embodiment
from dualmorph.data.normalize import NormStats, decode, encode
from dualmorph.models.flow import euler
from dualmorph.models.policy import Policy as ModelPolicy
from dualmorph.models.policy import PrefixInputs
from dualmorph.rng import Stream, make_stream


@dataclass(frozen=True)
class Obs:
    images: tuple[np.ndarray, ...]  # uint8 (H, W, 3), training orientation, EMBODIMENTS[e].camera_keys order
    state: np.ndarray  # (state_dim,) raw, unnormalized
    instruction: str


@runtime_checkable  # the test suite runs beartype over dualmorph, which isinstance-checks it
class Policy(Protocol):
    def reset(self, seed: int) -> None:
        """Start an episode; seed is the evaluator's per-episode seed (episode_seed)."""
        ...

    def act(self, obs: Obs) -> np.ndarray:
        """(n, action_dim) raw actions, executed in order before the next call."""
        ...


@runtime_checkable
class BatchPolicy(Protocol):
    """What evaluate_batched drives: one chunk per waiting episode, noise drawn from that episode's stream."""

    def act_batch(self, obs_list: Sequence[Obs], streams: Sequence[Stream]) -> list[np.ndarray]: ...


class CompiledDualMorphPolicy:
    """Fast compiled bf16 evaluator wrapper for a trained DualMorph Policy (Levers 07 & 16b).

    Supports both single-episode `Policy` (`reset` + `act`) and `act_batch(obs_list, streams)` for
    parallel sim servers. Compiles `prefix_kv` (default) and single-step `velocity`
    (`reduce-overhead`) under `torch.no_grad()` to avoid PyTorch 2.14 inference_mode TLS conflicts.
    """

    def __init__(
        self,
        model: ModelPolicy,
        vision_encode: Callable[[np.ndarray], Tensor],
        tokenizer: Any,
        embodiment: Embodiment,
        state_stats: NormStats,
        action_stats: NormStats,
        *,
        device: str | torch.device = "cuda",
        euler_steps: int = 10,
        compile_model: bool = True,
    ) -> None:
        self.embodiment: Embodiment = embodiment
        self.device = torch.device(device)
        self.euler_steps = euler_steps
        self.state_stats = state_stats
        self.action_stats = action_stats
        self._vision_encode = vision_encode
        self._tokenizer = tokenizer
        self._max_len = MAX_INSTRUCTION_TOKENS_BY_EMB[embodiment]
        self._tok_cache: dict[str, tuple[Tensor, Tensor]] = {}
        self._stream: Stream = make_stream(0, embodiment)

        self.dtype = torch.bfloat16 if self.device.type == "cuda" else torch.float32
        self.model = copy.deepcopy(model).to(self.device).eval()
        # As in training: bf16 parameters only. Casting the whole module would also round the rotary table.
        for p in self.model.parameters():
            p.data = p.data.to(self.dtype)
        self._use_compile = compile_model and self.device.type == "cuda"
        if self._use_compile:
            self._prefix_kv = torch.compile(self.model.prefix_kv, mode="default")
            self._velocity = torch.compile(self.model.velocity, mode="reduce-overhead")
        else:
            self._prefix_kv = self.model.prefix_kv
            self._velocity = self.model.velocity

    def reset(self, seed: int) -> None:
        self._stream = make_stream(seed, self.embodiment)

    def _tokenize(self, instructions: Sequence[str]) -> tuple[Tensor, Tensor]:
        missing = [txt for txt in dict.fromkeys(instructions) if txt not in self._tok_cache]
        if missing:
            tok = self._tokenizer(
                missing, padding="max_length", truncation=True, max_length=self._max_len, return_tensors="pt"
            )
            ids_t, mask_t = tok["input_ids"], tok["attention_mask"].bool()
            for row, txt in enumerate(missing):
                self._tok_cache[txt] = (ids_t[row].clone(), mask_t[row].clone())
        pairs = [self._tok_cache[txt] for txt in instructions]
        return (
            torch.stack([p[0] for p in pairs]).to(self.device),
            torch.stack([p[1] for p in pairs]).to(self.device),
        )

    def act_batch(self, obs_list: Sequence[Obs], streams: Sequence[Stream]) -> list[np.ndarray]:
        """Raw action chunks for several live episodes, one forward pass each. Batching them together made
        an action depend on which simulators happened to be waiting, so no evaluation repeated; and mixed
        batch sizes were no faster (2026-12-10: 36 ms per ALOHA observation alone, 60+ ms batched)."""
        return [self._act(o, s) for o, s in zip(obs_list, streams, strict=True)]

    def _act(self, obs: Obs, stream: Stream) -> np.ndarray:
        spec = EMBODIMENTS[self.embodiment]
        cuda = self.device.type == "cuda"
        with torch.no_grad(), torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=cuda):
            feats = self._vision_encode(np.stack(obs.images)).to(device=self.device, dtype=self.dtype)[None]
            ids, text_mask = self._tokenize([obs.instruction])
            view_mask = torch.ones((1, spec.n_views), dtype=torch.bool, device=self.device)
            prefix = PrefixInputs(features=feats, view_mask=view_mask, ids=ids, text_mask=text_mask)
            state = torch.from_numpy(encode(obs.state, self.state_stats).astype(np.float32))[None].to(self.device)
            a0 = torch.randn((1, H_MAX, spec.action_dim), generator=stream.torch).to(self.device)
            time_mask = torch.zeros((1, H_MAX), dtype=torch.bool, device=self.device)
            time_mask[:, : spec.horizon] = True

            kv, valid = self._prefix_kv(prefix)
            if self._use_compile:
                # Clone KV buffers so reduce-overhead CUDA graphs never alias across steps.
                kv = [(k.clone(), v.clone()) for k, v in kv]

            def velocity(a: Tensor, tau: Tensor) -> Tensor:
                if self._use_compile:
                    torch.compiler.cudagraph_mark_step_begin()
                return self._velocity(self.embodiment, kv, valid, state, a, tau, time_mask)

            pred = euler(velocity, a0, self.euler_steps)[0, : spec.exec_horizon].float().cpu().numpy()
        return decode(pred, self.action_stats)  # plan spec.horizon ahead, execute the first exec_horizon

    def act(self, obs: Obs) -> np.ndarray:
        return self.act_batch([obs], [self._stream])[0]
