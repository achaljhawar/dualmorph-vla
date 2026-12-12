"""01 §7.3 invariant tests: they guard the research claim. CPU, tiny model, both embodiments.

Each starts as a strict xfail and flips to passing when its phase lands (Phase 0 rule).
"""

from typing import Any

import pytest
import torch

from dualmorph.config import EMBODIMENTS, H_MAX, Embodiment, OptimConfig, Routing, Topology, TrainConfig
from dualmorph.models.flow import euler, fm_loss
from dualmorph.rng import make_stream, sample_flow_noise
from dualmorph.trainer import StepBatch, Trainer
from tests._tiny import BOTH, tiny_batch, tiny_policy

ROUTINGS = ["frozen", "coupled", "expert_first"]


def _zero(params) -> bool:
    return all(p.grad is None or not p.grad.any() for p in params)


@pytest.mark.parametrize("kv_mode", ["frozen", "coupled"])  # expert_first is one of these at every step
@pytest.mark.parametrize("e", ["franka", "aloha"])
def test_01_embodiment_param_isolation(e, kv_mode):
    # Shared trunk, so only the stems separate the embodiments.
    pol = tiny_policy("unified_shared_expert")
    other = "aloha" if e == "franka" else "franka"
    pol.loss(e, **tiny_batch(e).loss_kwargs(), kv_mode=kv_mode).mean().backward()
    groups = pol.groups()
    assert _nonzero([pol.stems[e].prompt])
    assert all(_nonzero([p]) for p in groups[f"stems_{e}"])
    assert _zero(groups[f"stems_{other}"])


def _noise_padding(x: torch.Tensor, valid: int, seed: int) -> torch.Tensor:
    y = x.clone()
    y[:, valid:] = 10 * torch.randn(y[:, valid:].shape, generator=torch.Generator().manual_seed(seed))
    return y


def test_02_time_mask_targets_and_inputs():
    e = "aloha"
    valid = EMBODIMENTS[e].horizon  # H_aloha = 50 of H_max = 60
    pol = tiny_policy()
    b = tiny_batch(e)
    ref = pol.loss(e, **b.loss_kwargs(), kv_mode="coupled")

    # Noise in padded targets, or in padded noise draws, leaves the loss bit-identical.
    for field in ("actions", "a0"):
        kw: dict[str, Any] = {**b.loss_kwargs(), field: _noise_padding(getattr(b, field), valid, seed=1)}
        assert torch.equal(pol.loss(e, **kw, kv_mode="coupled"), ref)

    # Padded input slots of A_tau cannot reach the valid timesteps' velocity (attention mask).
    kv, prefix_valid = pol.prefix_kv(b.prefix)
    v = pol.velocity(e, kv, prefix_valid, b.state, b.a0, b.tau, b.time_mask)
    v_noised = pol.velocity(e, kv, prefix_valid, b.state, _noise_padding(b.a0, valid, 2), b.tau, b.time_mask)
    assert torch.equal(v[:, :valid], v_noised[:, :valid])

    # Padded timesteps get exactly zero gradient.
    a0 = b.a0.clone().requires_grad_(True)
    kw = {**b.loss_kwargs(), "a0": a0}
    pol.loss(e, **kw, kv_mode="coupled").sum().backward()
    assert a0.grad is not None and not a0.grad[:, valid:].any() and a0.grad[:, :valid].any()


def _mask(b: int, valid: int) -> torch.Tensor:
    m = torch.zeros(b, 16, dtype=torch.bool)
    m[:, :valid] = True
    return m


def test_03_loss_normalization():
    # Franka chunks: 16 valid steps x 7 dims; ALOHA: 13 valid steps (of H_max 16) x 14 dims.
    for d, valid in ((7, 16), (14, 13)):
        a1 = torch.randn(2, 16, d, generator=torch.Generator().manual_seed(d))
        a0 = torch.zeros_like(a1)
        mask = _mask(2, valid)
        err = torch.full_like(a1, 0.5)
        err[:, valid:] = 100.0  # padding must not count
        # Equal per-entry error 0.5 gives per-sample loss 0.25 whatever the embodiment's shape.
        torch.testing.assert_close(fm_loss(a1 + err, a0, a1, mask), torch.full((2,), 0.25))

        # One unit error in one valid entry is averaged over valid entries only: 1 / (valid * d).
        err = torch.zeros_like(a1)
        err[1, 0, 0] = 1.0
        torch.testing.assert_close(fm_loss(a1 + err, a0, a1, mask), torch.tensor([0.0, 1 / (valid * d)]))


def _nonzero(params) -> bool:
    return any(p.grad is not None and p.grad.abs().sum() > 0 for p in params)


def test_04_frozen_no_vlm_grad():
    pol = tiny_policy("specialist", ("franka",))
    pol.loss("franka", **tiny_batch("franka").loss_kwargs(), kv_mode="frozen").mean().backward()
    groups = pol.groups()
    assert all(p.grad is None for p in groups["vlm"])
    assert _nonzero(groups["expert_franka"])


def test_05_coupled_vlm_grad():
    from dualmorph.models.vlm import _FusedVLMLayer

    pol = tiny_policy("specialist", ("aloha",))
    pol.loss("aloha", **tiny_batch("aloha").loss_kwargs(), kv_mode="coupled").mean().backward()
    for layer in pol.vlm.layers:  # every layer feeding the expert's KV cache
        assert isinstance(layer, _FusedVLMLayer)
        if layer.is_last:
            g = layer.kv_proj.weight.grad
            assert g is not None and g[: layer.kv_dim].abs().sum() > 0 and g[layer.kv_dim :].abs().sum() > 0
        else:
            g = layer.qkv_proj.weight.grad
            assert g is not None
            k_g = g[layer.q_dim : layer.q_dim + layer.kv_dim]
            v_g = g[layer.q_dim + layer.kv_dim :]
            assert k_g.abs().sum() > 0 and v_g.abs().sum() > 0
    assert _nonzero(pol.vlm.embed_tokens.parameters())


def test_cosine_schedule_anneals_the_lr_to_zero_after_warmup():
    # Only the overfit test uses cosine; production runs use warmup + constant + a linear cool-down.
    batches: dict[Embodiment, StepBatch] = {e: tiny_batch(e).step_batch() for e in BOTH}
    cos = Trainer(tiny_policy(), tiny_cfg("coupled", optim=OptimConfig(warmup_frac=0.1, schedule="cosine")))
    const = Trainer(tiny_policy(), tiny_cfg("coupled"))
    lrs: list[float] = []
    for _ in range(40):  # 40 steps, 4 of warmup
        lrs.append(next(g["lr"] for g in cos.optimizer.param_groups if g["name"] == "vlm"))
        cos.train_step(batches)
        const.train_step(batches)
    # lr_vlm = 1e-5; step 0: warmup 1/4 x cosine 1; step 20: cosine 1/2; step 39: 0.5 (1 + cos(39 pi / 40)).
    assert lrs[0] == pytest.approx(2.5e-6)
    assert lrs[20] == pytest.approx(5e-6)
    assert lrs[39] == pytest.approx(1.5413e-8, rel=1e-3)
    assert all(g["lr"] == pytest.approx(1e-4 if g["name"] != "vlm" else 1e-5) for g in const.optimizer.param_groups)


def test_cool_down_ends_a_constant_rate_linearly_at_zero():
    # Production (01a amendment, 2026-12-12): warmup, constant, then the last cooldown_steps fall linearly.
    batches: dict[Embodiment, StepBatch] = {e: tiny_batch(e).step_batch() for e in BOTH}
    t = Trainer(tiny_policy(), tiny_cfg("coupled", cooldown_steps=10, optim=OptimConfig(warmup_frac=0.1)))
    lrs: list[float] = []
    for _ in range(40):  # 4 warmup steps, 26 constant, 10 of cool-down
        lrs.append(next(g["lr"] for g in t.optimizer.param_groups if g["name"] == "expert_aloha"))
        t.train_step(batches)
    assert lrs[0] == pytest.approx(2.5e-5)
    assert lrs[3:31] == pytest.approx([1e-4] * 28)
    assert lrs[31:] == pytest.approx([1e-4 * (40 - s) / 10 for s in range(31, 40)])
    assert lrs[39] == pytest.approx(1e-5)  # last step: 1/10 of the rate, then 0


def test_a_branch_from_step_k_matches_a_run_with_its_cool_down_planned_from_the_start():
    # The pilot's cool-down branches stand in for matrix runs planned with N = k: same rate at every step.
    from dualmorph.config import branch_config
    from dualmorph.trainer import _warmup

    base = tiny_cfg("coupled").model_dump(exclude={"steps", "optim"})
    parent = TrainConfig(**{**base, "steps": 400, "branch_points": (200,), "optim": OptimConfig(warmup_frac=0.05)})
    branch = branch_config(parent, 200, 0.1)
    planned = TrainConfig(**{**base, "steps": 220, "cooldown_steps": 20, "optim": OptimConfig(warmup_frac=20 / 220)})
    assert planned.warmup_steps == branch.warmup_steps == parent.warmup_steps == 20
    assert [_warmup(branch, s) for s in range(220)] == [_warmup(planned, s) for s in range(220)]
    assert [_warmup(branch, s) for s in range(200)] == [_warmup(parent, s) for s in range(200)]


def test_06_expert_first_schedule():
    ef_cfg = tiny_cfg("expert_first")  # 40 steps, switch at 10, VLM LR ramp over 20 steps
    ef, cp = Trainer(tiny_policy(), ef_cfg), Trainer(tiny_policy(), tiny_cfg("coupled"))
    switch = ef_cfg.switch_step
    assert switch == 10
    batches: dict[Embodiment, StepBatch] = {e: tiny_batch(e).step_batch() for e in BOTH}
    vlm = next(g for g in ef.optimizer.param_groups if g["name"] == "vlm")["params"]
    w0 = [p.clone() for p in vlm]
    vlm_lr, ef_expert_lr, cp_expert_lr = {}, [], []
    for step in range(ef_cfg.steps):
        lrs = {g["name"]: g["lr"] for g in ef.optimizer.param_groups}
        vlm_lr[step] = lrs["vlm"]
        ef_expert_lr.append({n: lr for n, lr in lrs.items() if n != "vlm"})
        cp_expert_lr.append({g["name"]: g["lr"] for g in cp.optimizer.param_groups if g["name"] != "vlm"})
        if step == switch:  # nothing has touched the VLM yet
            assert all(torch.equal(p, p0) for p, p0 in zip(vlm, w0, strict=True))
            assert not any(p in ef.optimizer.state for p in vlm)
        ef.train_step(batches)
        cp.train_step(batches)
        if step == switch:  # the first coupled step creates AdamW state for every VLM param it reached
            reached = [p for p in vlm if p.grad is not None]
            assert reached and all(p in ef.optimizer.state for p in reached)

    # Linear ramp from 0 over ef_ramp_steps = 20, from the switch step, to lr_vlm = 1e-5.
    got = [vlm_lr[switch + k] for k in (0, 1, 10, 20)]
    torch.testing.assert_close(torch.tensor(got), torch.tensor([0.0, 5e-7, 5e-6, 1e-5]), rtol=1e-6, atol=0)
    assert ef_expert_lr == cp_expert_lr


def test_07_forward_equivalence():
    # expert_first is "frozen" before its switch step and "coupled" after (train.kv_mode, test #6).
    pol = tiny_policy()
    for e in BOTH:
        batch = tiny_batch(e).loss_kwargs()
        frozen = pol.loss(e, **batch, kv_mode="frozen")
        coupled = pol.loss(e, **batch, kv_mode="coupled")
        assert torch.equal(frozen, coupled)


def test_08_prefix_invariance_kv_parity():
    # 01a §3: training runs two passes (prefix KV, then expert), which is exact because the prefix
    # never attends to the suffix. Here: the expert leaves the cache untouched, and inference with
    # one cached KV for all 10 Euler steps equals recomputing the prefix at every step.
    pol = tiny_policy()
    for e in BOTH:
        b = tiny_batch(e)
        kv, valid = pol.prefix_kv(b.prefix)
        before = [(k.clone(), v.clone()) for k, v in kv]
        for seed in range(3):
            g = torch.Generator().manual_seed(seed)
            a, tau, state = torch.randn(b.a0.shape, generator=g), torch.rand(2, generator=g), torch.randn(b.state.shape)
            pol.velocity(e, kv, valid, state, a, tau, b.time_mask)
        for (k, v), (k0, v0) in zip(kv, before, strict=True):
            assert torch.equal(k, k0) and torch.equal(v, v0)

        def uncached(a, tau, b=b, e: Embodiment = e):
            kv, valid = pol.prefix_kv(b.prefix)
            return pol.velocity(e, kv, valid, b.state, a, tau, b.time_mask)

        horizon = int(b.time_mask[0].sum())
        ref = euler(uncached, b.a0, steps=10)[:, :horizon]
        torch.testing.assert_close(pol.predict_chunk(e, b.prefix, b.state, b.a0), ref, atol=1e-6, rtol=0)


def test_09_view_mask_isolation():
    pol = tiny_policy()
    b = tiny_batch("franka")
    assert not b.prefix.view_mask[:, 2].any()  # Franka has 2 cameras; the third slot is masked
    noised = tiny_batch("franka")
    noised.prefix.features[:, 2] = 10 * torch.randn(noised.prefix.features[:, 2].shape)

    kv, _ = pol.prefix_kv(b.prefix)
    kv_noised, _ = pol.prefix_kv(noised.prefix)
    for (k, v), (k2, v2) in zip(kv, kv_noised, strict=True):
        assert torch.equal(k, k2) and torch.equal(v, v2)
    assert torch.equal(
        pol.loss("franka", **b.loss_kwargs(), kv_mode="coupled"),
        pol.loss("franka", **noised.loss_kwargs(), kv_mode="coupled"),
    )


def test_10_ode_sanity():
    g = torch.Generator().manual_seed(0)
    a0, a1 = (torch.randn((4, 16, 14), generator=g, dtype=torch.float64) for _ in range(2))

    # The straight-line velocity A1 - A0 is integrated exactly.
    torch.testing.assert_close(euler(lambda a, tau: a1 - a0, a0, steps=10), a1, atol=1e-6, rtol=0)

    # Forward Euler on tau = 0, 0.1, ..., 0.9: v = 2*tau*(A1 - A0) moves 2 * 0.1 * 4.5 = 0.9 of the way.
    def v(a, tau):
        return 2 * tau[:, None, None] * (a1 - a0)

    torch.testing.assert_close(euler(v, a0, steps=10), a0 + 0.9 * (a1 - a0), atol=1e-6, rtol=0)


# #11 (normalization) lives in tests/test_normalize.py.


def tiny_cfg(
    routing: Routing = "coupled",
    topology: Topology = "unified_sep_expert",
    embodiments: tuple[Embodiment, ...] = BOTH,
    **kw,
) -> TrainConfig:
    frac = 0.25 if routing == "expert_first" else None
    return TrainConfig(
        name="tiny", routing=routing, topology=topology, embodiments=embodiments, seed=0, steps=40,
        expert_first_frac=frac, ef_ramp_steps=20, **{"batch_per_embodiment": 2, **kw},
    )  # fmt: skip


@pytest.mark.parametrize(
    ("topology", "embodiments", "expected"),
    [
        ("specialist", ("franka",), {"vlm", "expert_franka"}),
        ("unified_sep_expert", BOTH, {"vlm", "expert_franka", "expert_aloha"}),
        ("unified_shared_expert", BOTH, {"vlm", "expert_shared", "stems_franka", "stems_aloha"}),
    ],
)
@pytest.mark.parametrize("routing", ROUTINGS)
def test_12_param_groups(topology, embodiments, expected, routing):
    pol = tiny_policy(topology, embodiments)
    opt = Trainer(pol, tiny_cfg(routing, topology, embodiments)).optimizer
    groups = {g["name"]: g for g in opt.param_groups}
    assert set(groups) == expected
    assert all(g["initial_lr"] == (1e-5 if n == "vlm" else 1e-4) for n, g in groups.items())

    # Every parameter, trainable or currently frozen, sits in exactly one group (static groups).
    ids = [id(p) for g in opt.param_groups for p in g["params"]]
    assert len(ids) == len(set(ids)) and set(ids) == {id(p) for p in pol.parameters()}
    # SigLIP and the projector are not in the policy at all: the feature cache replaces them.
    assert not any("vision" in n or "connector" in n for n, _ in pol.named_parameters())
    # Frozen and expert-first start with a VLM that cannot receive gradients.
    assert all(p.requires_grad == (routing == "coupled") for p in groups["vlm"]["params"])


def test_13_init_identity_seed_pairing():
    # Data order and (A_0, tau) streams are paired in tests/test_sampler.py and tests/test_rng.py.
    # Routing is not a Policy argument, so the init cannot depend on it.
    usep = tiny_policy("unified_sep_expert", seed=3).group_hashes()
    s_f = tiny_policy("specialist", ("franka",), seed=3).group_hashes()
    s_a = tiny_policy("specialist", ("aloha",), seed=3).group_hashes()
    assert usep["expert_franka"] == s_f["expert_franka"]
    assert usep["expert_aloha"] == s_a["expert_aloha"]
    assert usep["vlm"] == s_f["vlm"] == s_a["vlm"]

    # Building ALOHA's modules first must not change Franka's init (no global-RNG dependence).
    assert tiny_policy("unified_sep_expert", ("aloha", "franka"), seed=3).group_hashes() == usep
    assert tiny_policy("unified_sep_expert", seed=4).group_hashes()["expert_franka"] != usep["expert_franka"]

    # U-shared: each stem is paired with the specialist's stem.
    shared = tiny_policy("unified_shared_expert", seed=3)
    stem = {n: p for n, p in tiny_policy("specialist", ("franka",), seed=3).stems["franka"].named_parameters()}
    for n, p in shared.stems["franka"].named_parameters():
        assert torch.equal(p, stem[n])


def test_14_separate_expert_isolation():
    pol = tiny_policy("unified_sep_expert")
    reached = {}
    for e in BOTH:
        pol.zero_grad(set_to_none=True)
        pol.loss(e, **tiny_batch(e).loss_kwargs(), kv_mode="coupled").mean().backward()
        other = "aloha" if e == "franka" else "franka"
        assert _zero(pol.groups()[f"expert_{other}"])
        reached[e] = {n for n, p in pol.named_parameters() if _nonzero([p])}
    shared = reached["franka"] & reached["aloha"]
    vlm = {n for n, _ in pol.vlm.named_parameters(prefix="vlm")}
    assert shared and shared <= vlm  # the VLM is the only module both embodiments train


def _probe_batches(embodiments: tuple[Embodiment, ...] = BOTH) -> dict[Embodiment, tuple[StepBatch, StepBatch]]:
    return {e: (tiny_batch(e, seed=10).step_batch(), tiny_batch(e, seed=11).step_batch()) for e in embodiments}


def test_13_diagnostics_never_perturb_training():
    # 01 §7.6: probing every step leaves losses, weights, optimizer and noise streams exactly as without it.
    runs = []
    for probe in (False, True):
        tr = Trainer(tiny_policy(), tiny_cfg("coupled"))
        losses = []
        for _ in range(3):
            if probe:
                assert tr.probe(_probe_batches())
            losses.append(tr.train_step({e: tiny_batch(e).step_batch() for e in BOTH})["loss"])
        runs.append((tr, torch.stack(losses)))
    (a, la), (b, lb) = runs
    assert torch.equal(la, lb)
    for (n, p), (_, q) in zip(a.policy.named_parameters(), b.policy.named_parameters(), strict=True):
        assert torch.equal(p, q), n
    for e in BOTH:
        assert torch.equal(a.streams[e].torch.get_state(), b.streams[e].torch.get_state())


def _layer_grads(pol) -> list[torch.Tensor]:
    return [
        torch.cat([(p.grad if p.grad is not None else torch.zeros_like(p)).flatten() for p in layer.parameters()])
        for layer in pol.vlm.layers
    ]


def test_h4_probe_logs_raw_per_layer_inner_products():
    # 01a §5 H4 step 1: three raw inner products per VLM layer, no ratios; plus per-batch squared norms.
    cfg = tiny_cfg("coupled")
    pol = tiny_policy()
    batches = _probe_batches()
    out = Trainer(pol, cfg).probe(batches)
    assert all(p.grad is None for p in pol.parameters())  # .grad untouched, so the next step is unaffected

    # Reference: ordinary backward per diagnostic batch, noise from stream "diag" in the documented order.
    s, g = make_stream(cfg.seed, "diag"), {}
    for e in BOTH:
        for i, b in enumerate(batches[e]):
            a0, tau = sample_flow_noise(s, 2, H_MAX, EMBODIMENTS[e].action_dim)
            pol.zero_grad(set_to_none=True)
            pol.loss(e, b.prefix, b.state, b.actions, b.time_mask, a0, tau, "coupled").mean().backward()
            g[e, i] = _layer_grads(pol)
    n_layers = len(pol.vlm.layers)

    def dots(x, y):
        return torch.stack([x[layer] @ y[layer] for layer in range(n_layers)])

    def mean(e):
        return [(a + b) / 2 for a, b in zip(g[e, 0], g[e, 1], strict=True)]

    torch.testing.assert_close(out["h4_cross"], dots(mean("franka"), mean("aloha")))
    for e in BOTH:
        torch.testing.assert_close(out[f"h4_within_{e}"], dots(g[e, 0], g[e, 1]))
        torch.testing.assert_close(out[f"h4_sqnorm_{e}"], torch.stack([dots(g[e, i], g[e, i]) for i in (0, 1)]))
    assert out["h4_cross"].shape == (n_layers,) and bool((out["h4_sqnorm_franka"] > 0).all())


def test_h4_probe_on_a_specialist_has_no_cross_term():
    out = Trainer(tiny_policy("specialist", ("aloha",)), tiny_cfg("coupled", "specialist", ("aloha",))).probe(
        _probe_batches(("aloha",))
    )
    assert set(out) == {"h4_within_aloha", "h4_sqnorm_aloha"}


@pytest.mark.parametrize("routing", ["frozen", "expert_first"])
def test_h4_probe_is_empty_while_the_vlm_gets_no_gradient(routing):
    assert Trainer(tiny_policy(), tiny_cfg(routing)).probe(_probe_batches()) == {}  # expert_first: before switch


def test_frozen_vlm_group_reports_a_zero_grad_norm_on_the_loss_device():
    out = Trainer(tiny_policy(), tiny_cfg("frozen")).train_step({e: tiny_batch(e).step_batch() for e in BOTH})
    assert out["grad_norm_vlm"].item() == 0 and out["grad_norm_vlm"].device == out["loss"].device
    assert out["clipped_vlm"].item() == 0


@pytest.mark.parametrize(("clip", "flag"), [(1e-9, 1.0), (1e9, 0.0)])
def test_clip_activation_is_flagged_per_group(clip, flag):
    cfg = tiny_cfg("coupled", optim=OptimConfig(clip_norm=clip))
    out = Trainer(tiny_policy(), cfg).train_step({e: tiny_batch(e).step_batch() for e in BOTH})
    assert {k: v.item() for k, v in out.items() if k.startswith("clipped_")} == {
        "clipped_vlm": flag, "clipped_expert_franka": flag, "clipped_expert_aloha": flag,
    }  # fmt: skip


def test_h4_probe_at_the_expert_first_switch_step():
    # A switch step that is also a diagnostic step: run() probes before train_step, so the probe must
    # already see a trainable VLM, and probing there must not change the trajectory.
    cfg = tiny_cfg("expert_first")
    runs = []
    for probe in (False, True):
        tr = Trainer(tiny_policy(), cfg)
        for _ in range(cfg.switch_step):
            tr.train_step({e: tiny_batch(e).step_batch() for e in BOTH})
        if probe:
            out = tr.probe(_probe_batches())
            assert out["h4_cross"].shape == (2,) and bool(torch.isfinite(out["h4_cross"]).all())
        runs.append((tr, tr.train_step({e: tiny_batch(e).step_batch() for e in BOTH})["loss"]))
    (a, la), (b, lb) = runs
    assert torch.equal(la, lb)
    for (n, p), (_, q) in zip(a.policy.named_parameters(), b.policy.named_parameters(), strict=True):
        assert torch.equal(p, q), n


def test_expert_first_trainer_built_past_the_switch_has_a_trainable_vlm():
    # Resume: a fresh Trainer whose step is set past the switch must not keep the VLM frozen.
    cfg = tiny_cfg("expert_first")
    tr = Trainer(tiny_policy(), cfg)
    tr.step = cfg.switch_step + 3
    tr.train_step({e: tiny_batch(e).step_batch() for e in BOTH})
    assert all(p.requires_grad for p in tr.policy.vlm.parameters())
    assert all(p.grad is not None for p in tr.policy.vlm.layers[0].parameters())


def test_expert_first_unfreezes_even_after_an_eval_train_toggle():
    # e.g. an open-loop eval before the switch calls policy.eval() then policy.train().
    cfg = tiny_cfg("expert_first")
    tr = Trainer(tiny_policy(), cfg)
    tr.policy.eval()
    tr.policy.train()
    tr.step = cfg.switch_step
    assert tr.probe(_probe_batches())
    assert all(p.requires_grad for p in tr.policy.vlm.parameters())


@pytest.mark.parametrize("routing", ROUTINGS)
def test_vlm_mode_matches_its_trainability(routing):
    # coupled and post-switch expert_first must run the VLM in the same mode.
    vlm = Trainer(tiny_policy(), tiny_cfg(routing)).policy.vlm
    assert all(m.training == (routing == "coupled") for m in vlm.modules())
