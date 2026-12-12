"""Seam E (01 §7.4): a 3-step run of the real model on real data and the real feature cache."""

import math
from typing import Any

import pytest

from dualmorph.config import EMBODIMENTS, FEATURE_ROOT, MAX_INSTRUCTION_TOKENS, TrainConfig


def _cache_complete(e: str) -> bool:
    expected = {"franka": 1693, "aloha": 800}[e]
    return sum(1 for _ in (FEATURE_ROOT / e).glob("*/*.npy")) == expected


@pytest.mark.slow
@pytest.mark.timeout(900)  # model load + H4 probe at step 0; the GPU may be shared with an eval
@pytest.mark.parametrize(
    ("topology", "embodiments", "routing"),
    [
        ("specialist", ("aloha",), "coupled"),
        ("specialist", ("aloha",), "frozen"),  # the VLM group has no gradients: its norm must stay on the GPU
        ("unified_sep_expert", ("franka", "aloha"), "coupled"),
    ],
)
def test_three_step_smoke(topology, embodiments, routing, tmp_path):
    if not all(_cache_complete(e) for e in embodiments):
        pytest.skip("feature cache still building")
    from dualmorph.train import run

    cfg = TrainConfig(
        name="smoke", routing=routing, topology=topology, embodiments=embodiments, seed=0, steps=3,
        batch_per_embodiment=2, checkpoints=(2,),
    )  # fmt: skip
    logs: list[dict] = []
    out = run(cfg, device="cuda", log=logs.append, save_dir=tmp_path)

    first = logs[0]
    assert set(first["init_hashes"]) == {"vlm", *(f"expert_{e}" for e in embodiments)}
    assert set(first["split"]) == set(embodiments) and {"git_sha", "dirty", "config_hash"} <= set(first)
    # Step 0 is a diagnostic step: raw per-layer H4 quantities, only when the VLM gets gradients.
    step0 = logs[1]
    assert step0["step"] == 0
    if routing == "coupled":
        assert len(step0[f"h4_within_{embodiments[0]}"]) == 16
        assert ("h4_cross" in step0) == (len(embodiments) == 2)
        assert all(map(math.isfinite, step0[f"h4_sqnorm_{embodiments[0]}"][0]))
    else:
        assert not any(k.startswith("h4_") for k in step0)
    assert out["seen"] == dict.fromkeys(embodiments, 6)  # the run's own counter check passed too
    last = logs[-1]
    assert last["step"] == 2
    for e in embodiments:
        assert math.isfinite(last[f"loss_{e}"]) and last[f"loss_{e}"] > 0
        assert last[f"grad_norm_expert_{e}"] > 0
    assert (last["grad_norm_vlm"] > 0) == (routing == "coupled")
    assert 0 <= last["clip_frac_vlm"] <= 1
    assert (tmp_path / "log.jsonl").read_text().count("\n") == len(logs)

    # Checkpoints at the requested step and at the end; the final one reloads into a fresh policy.
    import torch

    assert {p.name for p in tmp_path.glob("*.pt")} == {"step_2.pt", "step_3.pt"}
    latest = torch.load(tmp_path / "step_3.pt", map_location="cpu", weights_only=False)
    assert latest["step"] == 3 and "optimizer" not in latest
    # Every checkpoint carries what evaluation needs to decode actions (eval may not import loaders).
    for e in embodiments:
        data = latest["data"][e]
        assert len(data["split_fingerprint"]) == 16
        assert data["action_stats"]["mean"].shape == (EMBODIMENTS[e].action_dim,)
        assert data["state_stats"]["std"].shape == (EMBODIMENTS[e].state_dim,)
    from dualmorph.train import load_policy

    ckpt = torch.load(tmp_path / "step_3.pt", map_location="cuda", weights_only=False)
    fresh = load_policy(cfg, "cuda")
    assert fresh.group_hashes() == ckpt["init_hashes"]  # same seed, same init
    fresh.load_state_dict(ckpt["policy"])
    assert fresh.group_hashes() != ckpt["init_hashes"]  # trained weights restored


@pytest.mark.slow
def test_instructions_pad_to_a_fixed_length():
    # A fixed text length keeps shapes static for torch.compile (01a §3); 48 is SmolVLA's max length.
    import numpy as np

    from dualmorph.train import load_tokenizer, to_step_batch

    b = {
        "instruction": ["pick up the bowl", "open the top drawer and put the bowl inside"],
        "features": __import__("torch").zeros(2, 3, 64, 960), "view_mask": np.ones((2, 3), bool),
        "state": np.zeros((2, 8), np.float32), "actions": np.zeros((2, 16, 7), np.float32),
        "time_mask": np.ones((2, 16), bool),
    }  # fmt: skip
    sb = to_step_batch(b, load_tokenizer(), "cpu")
    assert sb.prefix.ids.shape == (2, MAX_INSTRUCTION_TOKENS)
    assert sb.prefix.text_mask.sum(1).tolist()[0] < sb.prefix.text_mask.sum(1).tolist()[1] < MAX_INSTRUCTION_TOKENS


@pytest.mark.slow
@pytest.mark.timeout(900)  # two model loads + the first compile
def test_compiled_training_matches_eager():
    """01a §3: production steps run a torch.compile'd loss. Same init, same batches: compiled and eager
    losses and weights agree to bf16 noise (eager vs a rerun of eager differs by ~1e-3 in grads)."""
    if not _cache_complete("aloha"):
        pytest.skip("feature cache still building")
    import numpy as np
    import torch

    from dualmorph.config import DATA_ROOTS, Embodiment
    from dualmorph.data.features import FeatureCache
    from dualmorph.data.loaders import TrainingSet
    from dualmorph.models.vision import feature_key
    from dualmorph.train import load_policy, load_tokenizer, to_step_batch
    from dualmorph.trainer import StepBatch, Trainer

    ts = TrainingSet("aloha", DATA_ROOTS["aloha"])
    cache = FeatureCache(FEATURE_ROOT, "aloha", feature_key())
    tok = load_tokenizer()
    batches: list[dict[Embodiment, StepBatch]] = [
        {"aloha": to_step_batch(ts.batch(np.arange(8 * k, 8 * k + 8), cache), tok, "cuda")} for k in range(3)
    ]
    out = {}
    for compiled in (False, True):
        cfg = TrainConfig(
            name="compile", routing="coupled", topology="specialist", embodiments=("aloha",), seed=0, steps=3,
            batch_per_embodiment=8, compile=compiled,
        )  # fmt: skip
        policy = load_policy(cfg, "cuda")
        trainer = Trainer(policy, cfg)
        losses = [trainer.train_step(b)["loss"].item() for b in batches]
        out[compiled] = losses, torch.cat([p.detach().flatten().float() for p in policy.parameters()])
    (le, we), (lc, wc) = out[False], out[True]
    assert lc == pytest.approx(le, rel=1e-2)
    assert ((wc - we).norm() / we.norm()).item() < 1e-3


@pytest.mark.slow
@pytest.mark.timeout(1200)  # three model loads
def test_a_cool_down_branch_equals_the_run_planned_with_it(tmp_path):
    """The pilot judges checkpoint k by a cool-down branched off its saved state; a matrix run planned with
    N = k trains straight through. Same seed, same data order, same rate at every step: same weights."""
    if not _cache_complete("aloha"):
        pytest.skip("feature cache still building")
    import torch

    from dualmorph.config import OptimConfig, branch_config
    from dualmorph.train import run

    base: dict[str, Any] = dict(routing="coupled", topology="specialist", embodiments=("aloha",), seed=0,
                                batch_per_embodiment=2, compile=False)  # fmt: skip
    parent = TrainConfig(name="p", steps=8, branch_points=(4, 8), optim=OptimConfig(warmup_frac=2 / 8), **base)
    run(parent, device="cuda", log=lambda r: None, save_dir=tmp_path / "p")
    assert {p.name for p in (tmp_path / "p").glob("state_*.pt")} == {"state_4.pt", "state_8.pt"}
    branch = branch_config(parent, 4, 1.0)  # 4 constant steps + 4 of cool-down
    out = run(branch, device="cuda", log=lambda r: None, save_dir=tmp_path / "b",
              branch_from=tmp_path / "p" / "state_4.pt")  # fmt: skip
    assert out["seen"] == {"aloha": 16}
    planned = TrainConfig(name="n", steps=8, cooldown_steps=4, optim=OptimConfig(warmup_frac=2 / 8), **base)
    run(planned, device="cuda", log=lambda r: None, save_dir=tmp_path / "n")

    def weights(d, n):
        w = torch.load(d / f"step_{n}.pt", map_location="cpu", weights_only=False)["policy"]
        return torch.cat([v.flatten().float() for v in w.values()])

    wb, wn, wp = weights(tmp_path / "b", 8), weights(tmp_path / "n", 8), weights(tmp_path / "p", 8)
    assert ((wb - wn).norm() / wn.norm()).item() < 1e-4  # bf16 compute is not bitwise repeatable on the GPU
    assert ((wp - wn).norm() / wn.norm()).item() > 10 * ((wb - wn).norm() / wn.norm()).item()  # the rate mattered

    bad = branch.model_copy(update={"seed": 1})
    with pytest.raises(ValueError, match="cannot branch"):
        run(bad, device="cuda", log=lambda r: None, save_dir=tmp_path / "x", branch_from=tmp_path / "p" / "state_4.pt")


@pytest.mark.slow
@pytest.mark.timeout(900)
def test_a_crash_while_saving_a_branch_point_does_not_lose_it(tmp_path, monkeypatch):
    """Step k is both a resume point and a branch point. A crash while state_k.pt is written must not
    leave a latest.pt@k behind, or the resume starts after k and state_k.pt never exists."""
    if not _cache_complete("aloha"):
        pytest.skip("feature cache still building")
    from dualmorph import train
    from dualmorph.config import OptimConfig

    cfg = TrainConfig(name="c", routing="coupled", topology="specialist", embodiments=("aloha",), seed=0,
                      batch_per_embodiment=2, compile=False, steps=6, branch_points=(4, 6),
                      optim=OptimConfig(warmup_frac=2 / 6))  # fmt: skip
    real = train.save_resume_point

    def crash_once(save_dir, k, *a, name="latest.pt", **kw):
        if name == "state_4.pt" and not (save_dir / ".crashed").exists():
            (save_dir / ".crashed").touch()
            raise OSError("disk went away")
        return real(save_dir, k, *a, name=name, **kw)

    monkeypatch.setattr(train, "save_resume_point", crash_once)
    with pytest.raises(OSError, match="disk went away"):
        train.run(cfg, device="cuda", log=lambda r: None, save_dir=tmp_path / "c", resume_every=4)
    train.run(cfg, device="cuda", log=lambda r: None, save_dir=tmp_path / "c", resume_every=4, resume=True)
    assert {p.name for p in (tmp_path / "c").glob("state_*.pt")} == {"state_4.pt", "state_6.pt"}
