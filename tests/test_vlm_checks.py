"""Exploratory measurements of the VLM: the arithmetic, and putting fine-tuned layers back in the full model."""

from typing import Any

import numpy as np
import pytest
import torch

from dualmorph.eval import vlm_checks
from dualmorph.models.vlm import VLMPrefix, copy_into
from tests._tiny import tiny_text_model


def test_a_fine_tuned_prefix_goes_back_into_the_full_model():
    full = tiny_text_model(layers=4)
    later = {k: v.clone() for k, v in full.state_dict().items() if k.startswith(("layers.3.", "norm."))}
    prefix = VLMPrefix.from_text_model(full, n_layers=3)
    with torch.no_grad():
        for i, p in enumerate(prefix.parameters()):
            p.mul_(1 + 0.01 * (i + 1))  # "fine-tune"
    copy_into(prefix, full)
    again = VLMPrefix.from_text_model(full, n_layers=3).state_dict()
    for k, v in prefix.state_dict().items():
        torch.testing.assert_close(again[k], v, msg=k)
    assert all(torch.equal(full.state_dict()[k], v) for k, v in later.items())  # the rest stays pretrained


def test_the_copied_prefix_computes_the_same_thing():
    """The full model's own forward pass, up to the kept layers, equals the prefix's."""
    full = tiny_text_model(layers=3)
    prefix = VLMPrefix.from_text_model(full, n_layers=3)
    with torch.no_grad():
        for p in prefix.parameters():
            p.mul_(1.05)
    copy_into(prefix, full)
    ids = torch.randint(0, 100, (2, 6))
    emb = prefix.embed_tokens(ids)
    pos = torch.arange(6).expand(2, 6)
    causal = torch.ones(6, 6, dtype=torch.bool).tril().expand(2, 6, 6)  # the full model is causal
    seen = []
    norm: Any = prefix.layers[2].input_layernorm
    norm.register_forward_pre_hook(lambda _, x: seen.append(x[0]))
    prefix.layers_kv(emb, causal, pos)
    want = full(input_ids=ids, output_hidden_states=True).hidden_states[2]
    torch.testing.assert_close(seen[0], want, rtol=1e-4, atol=1e-5)


def test_accuracy_is_judged_against_the_best_constant_answer():
    out = vlm_checks.accuracy(["Yes.", "yes", "No", "a Dog"], ["yes", "no", "no", "the dog"])
    assert out["accuracy"] == 75.0 and out["chance"] == 50.0 and out["above_floor"]
    assert not vlm_checks.accuracy(["yes"] * 4, ["yes", "no", "no", "yes"])["above_floor"]


def test_auc():
    assert vlm_checks.auc(np.array([0.1, 0.4, 0.35, 0.8]), np.array([False, False, True, True])) == 0.75
    assert np.isnan(vlm_checks.auc(np.array([0.1, 0.2]), np.array([True, True])))


def test_probe_transfers_exactly_when_the_direction_is_shared():
    rng = np.random.default_rng(0)
    n, d = 600, 8
    f, a = rng.normal(size=(n, d)), rng.normal(size=(n, d)) * 3 + 5  # another robot: shifted and scaled
    closed = {"franka": f[:, 0] > 0, "aloha_left": a[:, 0] > 5, "aloha_right": a[:, 1] > 5}
    half = np.arange(n) % 2 == 0
    out = vlm_checks.probes({"franka": f, "aloha": a}, closed, {"franka": half, "aloha": half})
    assert out["franka->franka"] > 0.95 and out["franka->aloha_left"] > 0.95
    assert out["franka->aloha_right"] == pytest.approx(0.5, abs=0.1)  # it reads another feature
    assert "aloha_left->aloha_right" not in out


def test_cka():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(400, 6))
    q, _ = np.linalg.qr(rng.normal(size=(6, 6)))
    assert vlm_checks.cka(x, 3 * x @ q + 1) == pytest.approx(1.0)  # rotation, scale and shift do not count
    assert vlm_checks.cka(x, rng.normal(size=(400, 6))) < 0.1
