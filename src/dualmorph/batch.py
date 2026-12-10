"""A collated batch of frames -> the model's inputs. Both training and evaluation go through here."""

from __future__ import annotations

import threading
from typing import Any

import torch

from dualmorph.config import MAX_INSTRUCTION_TOKENS
from dualmorph.models.policy import PrefixInputs
from dualmorph.trainer import StepBatch


class TokenCache:
    """Memoises fixed-length tokenisation per unique instruction string (exact match to tokenizer).
    The prefetcher and the H4 probe share it from two threads, and a Hugging Face fast tokenizer keeps its
    padding length as state: unlocked, one thread's length lands in the other's tokens."""

    def __init__(self, tokenizer: Any) -> None:
        self._tok = tokenizer
        self._cache: dict[tuple[int, str], tuple[torch.Tensor, torch.Tensor]] = {}
        self._lock = threading.Lock()

    def encode(self, instructions: list[str], max_length: int) -> tuple[torch.Tensor, torch.Tensor]:
        with self._lock:
            missing = [txt for txt in dict.fromkeys(instructions) if (max_length, txt) not in self._cache]
            if missing:
                tok = self._tok(
                    missing, padding="max_length", truncation=True, max_length=max_length, return_tensors="pt"
                )
                ids_t, mask_t = tok["input_ids"], tok["attention_mask"].bool()
                for row, txt in enumerate(missing):
                    self._cache[(max_length, txt)] = (ids_t[row].clone(), mask_t[row].clone())
            pairs = [self._cache[(max_length, txt)] for txt in instructions]
        return torch.stack([p[0] for p in pairs]), torch.stack([p[1] for p in pairs])


def _pin_step_batch(sb: StepBatch) -> StepBatch:
    p = sb.prefix
    return StepBatch(
        prefix=PrefixInputs(
            features=p.features.pin_memory(),
            view_mask=p.view_mask.pin_memory(),
            ids=p.ids.pin_memory(),
            text_mask=p.text_mask.pin_memory(),
        ),
        state=sb.state.pin_memory(),
        actions=sb.actions.pin_memory(),
        time_mask=sb.time_mask.pin_memory(),
    )


def move_step_batch(sb: StepBatch, device: str | torch.device, *, non_blocking: bool = True) -> StepBatch:
    p = sb.prefix
    return StepBatch(
        prefix=PrefixInputs(
            features=p.features.to(device, non_blocking=non_blocking),
            view_mask=p.view_mask.to(device, non_blocking=non_blocking),
            ids=p.ids.to(device, non_blocking=non_blocking),
            text_mask=p.text_mask.to(device, non_blocking=non_blocking),
        ),
        state=sb.state.to(device, non_blocking=non_blocking),
        actions=sb.actions.to(device, non_blocking=non_blocking),
        time_mask=sb.time_mask.to(device, non_blocking=non_blocking),
    )


def to_step_batch(
    b: dict[str, Any],
    tokenizer: Any,
    device: str | torch.device,
    *,
    max_length: int = MAX_INSTRUCTION_TOKENS,
    token_cache: TokenCache | None = None,
    pin: bool = False,
) -> StepBatch:
    """A TrainingSet.batch (with features) -> model inputs on device; instructions tokenised here."""
    if token_cache is not None:
        ids, text_mask = token_cache.encode(b["instruction"], max_length)
    else:
        tok = tokenizer(
            b["instruction"], padding="max_length", truncation=True, max_length=max_length, return_tensors="pt"
        )  # fixed length: static shapes for torch.compile
        ids, text_mask = tok["input_ids"], tok["attention_mask"].bool()
    cpu_sb = StepBatch(
        prefix=PrefixInputs(
            features=b["features"],
            view_mask=torch.from_numpy(b["view_mask"]),
            ids=ids,
            text_mask=text_mask,
        ),
        state=torch.from_numpy(b["state"]),
        actions=torch.from_numpy(b["actions"]),
        time_mask=torch.from_numpy(b["time_mask"]),
    )
    if pin:
        cpu_sb = _pin_step_batch(cpu_sb)
    if str(device) == "cpu":
        return cpu_sb
    return move_step_batch(cpu_sb, device, non_blocking=True)
