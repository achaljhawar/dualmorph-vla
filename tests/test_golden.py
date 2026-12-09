"""01 §7.4 golden and overfit tests."""

import json
from pathlib import Path

import pytest
import torch

from dualmorph.config import Embodiment
from dualmorph.trainer import StepBatch, Trainer
from tests._tiny import BOTH, tiny_batch, tiny_policy
from tests.test_invariants import tiny_cfg

GOLDEN = Path(__file__).parent / "golden" / "loss.json"


def test_golden_loss(request):
    # Fixed seed, fixed 4-sample batches, fp32 CPU: step-0 and step-10 losses of a coupled U-sep run.
    # A determinism and regression check only: over 10 steps the per-step (A_0, tau) noise dominates
    # the loss, so whether the model learns is checked by the overfit test.
    trainer = Trainer(tiny_policy(seed=0), tiny_cfg("coupled", batch_per_embodiment=4))
    batches: dict[Embodiment, StepBatch] = {e: tiny_batch(e, b=4, seed=7).step_batch() for e in BOTH}
    losses = [trainer.train_step(batches)["loss"].item() for _ in range(11)]
    got = {"step_0": losses[0], "step_10": losses[10]}
    if request.config.getoption("--update-golden"):
        GOLDEN.parent.mkdir(exist_ok=True)
        GOLDEN.write_text(json.dumps(got, indent=2) + "\n")
    assert GOLDEN.exists(), "no golden snapshot: run pytest --update-golden once, then commit it"
    want = json.loads(GOLDEN.read_text())
    assert got == pytest.approx(want, abs=1e-5, rel=0)


@pytest.mark.slow
@pytest.mark.timeout(3600)  # ~30 min on the GB10: 3000 steps of the real model at batch 32
def test_overfit_one_episode():
    """01 §7.4: the ODE-integrated chunk (10 Euler steps, fixed noise) of every frame of one real episode
    gets within MSE < 1e-3 of its targets (normalized units), masked to the valid steps. Production LRs,
    annealed by a cosine to 0: with a constant LR the error plateaus near 2e-3 (lr 1e-4 and 3e-4 probes,
    2026-12-09), the optimizer's noise floor, not the model's capacity (cosine reached 6.5e-4)."""
    import numpy as np

    from dualmorph.config import DATA_ROOTS, EMBODIMENTS, FEATURE_ROOT, H_MAX, OptimConfig, TrainConfig
    from dualmorph.data.features import FeatureCache
    from dualmorph.data.loaders import TrainingSet
    from dualmorph.models.policy import PrefixInputs
    from dualmorph.models.vision import feature_key
    from dualmorph.train import load_policy, load_tokenizer, to_step_batch
    from tests.test_train_smoke import _cache_complete

    e: Embodiment = "franka"
    if not _cache_complete(e):
        pytest.skip("feature cache still building")
    steps = 3000
    cfg = TrainConfig(
        name="overfit", routing="coupled", topology="specialist", embodiments=(e,), seed=0, steps=steps,
        batch_per_embodiment=32, optim=OptimConfig(schedule="cosine"),
    )  # fmt: skip
    ts = TrainingSet(e, DATA_ROOTS[e])
    n = 0
    while ts.episode_of(n) == ts.episode_of(0):
        n += 1
    full = to_step_batch(ts.batch(np.arange(n), FeatureCache(FEATURE_ROOT, e, feature_key())), load_tokenizer(), "cuda")
    policy = load_policy(cfg, "cuda")
    trainer = Trainer(policy, cfg)

    def rows(i: torch.Tensor) -> StepBatch:
        p = full.prefix
        prefix = PrefixInputs(p.features[i], p.view_mask[i], p.ids[i], p.text_mask[i])
        return StepBatch(prefix, full.state[i], full.actions[i], full.time_mask[i])

    g = torch.Generator().manual_seed(1)
    for _ in range(steps):
        trainer.train_step({e: rows(torch.randint(0, n, (32,), generator=g).cuda())})

    h, da = EMBODIMENTS[e].horizon, EMBODIMENTS[e].action_dim
    a0 = torch.randn(n, H_MAX, da, generator=torch.Generator().manual_seed(0)).cuda()
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        pred = policy.predict_chunk(e, full.prefix, full.state, a0)
    mask = full.time_mask[:, :h, None].expand(-1, -1, da)
    mse = torch.where(mask, (pred.float() - full.actions[:, :h]) ** 2, 0.0).sum() / mask.sum()
    assert mse.item() < 1e-3
