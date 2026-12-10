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
from dualmorph.data.normalize import QuantileStats, decode, encode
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


class CompiledDualMorphPolicy:
    """Fast compiled bf16 evaluator wrapper for a trained DualMorph Policy (Levers 07 & 16b).

    Supports both single-episode `Policy` (`reset` + `act`) and batched `act_batch(obs_list, streams)`
    for parallel sim servers. Compiles `prefix_kv` (default) and single-step `velocity`
    (`reduce-overhead`) under `torch.no_grad()` to avoid PyTorch 2.14 inference_mode TLS conflicts.
    """

    def __init__(
        self,
        model: ModelPolicy,
        vision_encode: Callable[[np.ndarray], Tensor],
        tokenizer: Any,
        embodiment: Embodiment,
        state_stats: QuantileStats,
        action_stats: QuantileStats,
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

        use_bf16 = self.device.type == "cuda"
        self.dtype = torch.bfloat16 if use_bf16 else torch.float32
        self.model = copy.deepcopy(model).to(device=self.device, dtype=self.dtype).eval()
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

    def _sample_a0(self, streams: Sequence[Stream]) -> Tensor:
        da = EMBODIMENTS[self.embodiment].action_dim
        rows = [torch.randn((H_MAX, da), generator=s.torch, dtype=torch.float32) for s in streams]
        return torch.stack(rows).to(device=self.device, dtype=self.dtype)

    def act_batch(self, obs_list: Sequence[Obs], streams: Sequence[Stream]) -> list[np.ndarray]:
        """Predict raw action chunks for a batch of live simulator observations."""
        b = len(obs_list)
        if b == 0:
            return []
        spec = EMBODIMENTS[self.embodiment]
        v = spec.n_views
        # Encode all (b * v) camera frames in one batched SigLIP pass.
        imgs = np.stack([img for o in obs_list for img in o.images], axis=0)
        with torch.no_grad():
            feats = self._vision_encode(imgs).to(device=self.device, dtype=self.dtype).unflatten(0, (b, v))
            view_mask = torch.ones((b, v), dtype=torch.bool, device=self.device)
            ids, text_mask = self._tokenize([o.instruction for o in obs_list])
            prefix = PrefixInputs(features=feats, view_mask=view_mask, ids=ids, text_mask=text_mask)
            states = np.stack([encode(o.state, self.state_stats) for o in obs_list]).astype(np.float32)
            state_t = torch.from_numpy(states).to(device=self.device, dtype=self.dtype)
            a0 = self._sample_a0(streams)
            time_mask = torch.zeros((b, H_MAX), dtype=torch.bool, device=self.device)
            time_mask[:, : spec.horizon] = True

            kv, valid = self._prefix_kv(prefix)
            if self._use_compile:
                # Clone KV buffers so reduce-overhead CUDA graphs never alias across steps.
                kv = [(k.clone(), val.clone()) for k, val in kv]

            def _vel(a: Tensor, tau: Tensor) -> Tensor:
                if self._use_compile:
                    torch.compiler.cudagraph_mark_step_begin()
                return self._velocity(self.embodiment, kv, valid, state_t, a, tau.to(self.dtype), time_mask)

            pred = euler(_vel, a0, self.euler_steps)[:, : spec.horizon].float().cpu().numpy()
        return [decode(pred[i], self.action_stats) for i in range(b)]

    def act(self, obs: Obs) -> np.ndarray:
        return self.act_batch([obs], [self._stream])[0]
