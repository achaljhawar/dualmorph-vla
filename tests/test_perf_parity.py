"""Parity tests for Gold Standard runtime levers (Levers 01-08)."""

from __future__ import annotations

import numpy as np
import torch

from dualmorph.config import MAX_INSTRUCTION_TOKENS_BY_EMB, Embodiment
from dualmorph.models.policy import PrefixInputs
from dualmorph.train import TokenCache, _BatchPrefetcher
from dualmorph.trainer import StepBatch
from tests._tiny import tiny_batch, tiny_policy


class _FakeTokenizer:
    def __call__(self, texts, *, padding, truncation, max_length, return_tensors):
        assert padding == "max_length" and truncation and return_tensors == "pt"
        rows_ids, rows_mask = [], []
        for txt in texts:
            toks = [1 + (ord(c) % 90) for c in txt][:max_length]
            mask = [1] * len(toks) + [0] * (max_length - len(toks))
            toks = toks + [0] * (max_length - len(toks))
            rows_ids.append(toks)
            rows_mask.append(mask)
        return {"input_ids": torch.tensor(rows_ids, dtype=torch.long), "attention_mask": torch.tensor(rows_mask)}


def test_token_cache_matches_tokenizer_bitwise():
    tok = _FakeTokenizer()
    cache = TokenCache(tok)
    texts = ["pick up cup", "open drawer", "pick up cup", "stack blocks"]
    for max_len in (24, 48):
        ref = tok(texts, padding="max_length", truncation=True, max_length=max_len, return_tensors="pt")
        ids, mask = cache.encode(texts, max_len)
        assert torch.equal(ids, ref["input_ids"])
        assert torch.equal(mask, ref["attention_mask"].bool())
        # Second call hits cache identically.
        ids2, mask2 = cache.encode(texts, max_len)
        assert torch.equal(ids2, ids) and torch.equal(mask2, mask)


def test_batch_prefetcher_preserves_exact_order():
    seq = [{"franka": np.array([i, i + 1])} for i in range(6)]
    built = []

    def build_cpu(idx: dict[str, np.ndarray]) -> dict[Embodiment, StepBatch]:
        built.append(int(idx["franka"][0]))
        return {"franka": tiny_batch("franka", b=2, seed=int(idx["franka"][0])).step_batch()}

    pf = _BatchPrefetcher(iter(seq), len(seq), build_cpu, "cpu", maxsize=2)
    try:
        got = [pf.next_batch() for _ in range(len(seq))]
    finally:
        pf.close()
    assert [int(idx["franka"][0]) for idx, _ in got] == list(range(6))
    for i, (_, sb) in enumerate(got):
        ref = tiny_batch("franka", b=2, seed=i).step_batch()
        assert torch.equal(sb["franka"].state, ref.state)
        assert torch.equal(sb["franka"].prefix.ids, ref.prefix.ids)


def test_unpadded_franka_prefix_matches_padded_loss_and_grads():
    """Lever 03: dropping Franka's dead 3rd view + trailing masked text padding is mathematically identical."""
    pol_pad = tiny_policy("specialist", ("franka",), seed=0)
    pol_unpad = tiny_policy("specialist", ("franka",), seed=0)
    tb = tiny_batch("franka", b=4, seed=3)
    kw = tb.loss_kwargs()
    p = kw["prefix"]
    assert not p.view_mask[:, 2].any()
    # Keep all valid text tokens; ensure trailing tokens past cut are masked False.
    t_cut = int(p.text_mask.sum(dim=1).max().item())
    assert not p.text_mask[:, t_cut:].any()
    unpad_prefix = PrefixInputs(
        features=p.features[:, :2],
        view_mask=p.view_mask[:, :2],
        ids=p.ids[:, :t_cut],
        text_mask=p.text_mask[:, :t_cut],
    )
    loss_pad = pol_pad.loss("franka", **kw, kv_mode="coupled").mean()
    loss_unpad = pol_unpad.loss("franka", **{**kw, "prefix": unpad_prefix}, kv_mode="coupled").mean()
    torch.testing.assert_close(loss_unpad, loss_pad, atol=1e-5, rtol=1e-5)

    loss_pad.backward()
    loss_unpad.backward()
    for (n, p1), (_, p2) in zip(pol_pad.named_parameters(), pol_unpad.named_parameters(), strict=True):
        if p1.grad is None:
            assert p2.grad is None, n
        else:
            assert p2.grad is not None, n
            torch.testing.assert_close(p2.grad, p1.grad, atol=1e-5, rtol=1e-5)
    assert MAX_INSTRUCTION_TOKENS_BY_EMB["franka"] == 24
    assert MAX_INSTRUCTION_TOKENS_BY_EMB["aloha"] == 48
