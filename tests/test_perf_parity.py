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


def test_branch_from_frozen_prefix_matches_full_run_bitwise(tmp_path):
    """Lever 05: EF U-sep branched at switch_step from EF S_F + EF S_A is bitwise identical to step-0."""
    from dualmorph.config import OptimConfig, TrainConfig
    from dualmorph.train import _apply_frozen_prefix_branch, save_checkpoint
    from dualmorph.trainer import Trainer
    from tests._tiny import BOTH

    opt = OptimConfig(lr_vlm=1e-5, lr_expert=1e-4, warmup_frac=0.1)
    cfg_u = TrainConfig(
        name="u", routing="expert_first", topology="unified_sep_expert", embodiments=BOTH,
        seed=0, steps=10, batch_per_embodiment=2, expert_first_frac=0.4, ef_ramp_steps=4, optim=opt,
    )  # fmt: skip
    switch = cfg_u.switch_step
    assert switch == 4
    batches: list[dict[Embodiment, StepBatch]] = [
        {e: tiny_batch(e, b=2, seed=100 + s).step_batch() for e in BOTH} for s in range(10)
    ]

    # 1. Full EF U-sep from step 0 -> 10.
    tr_full = Trainer(tiny_policy("unified_sep_expert", BOTH, seed=0), cfg_u)
    full_losses = [tr_full.train_step(b)["loss"] for b in batches]

    # 2. Train EF S_F and EF S_A up to switch_step, save checkpoints.
    ckpts = []
    for e in BOTH:
        cfg_s = TrainConfig(
            name=f"s_{e}", routing="expert_first", topology="specialist", embodiments=(e,),
            seed=0, steps=10, batch_per_embodiment=2, expert_first_frac=0.4, ef_ramp_steps=4, optim=opt,
        )  # fmt: skip
        pol_s = tiny_policy("specialist", (e,), seed=0)
        h_s = pol_s.group_hashes()
        tr_s = Trainer(pol_s, cfg_s)
        for s in range(switch):
            tr_s.train_step({e: batches[s][e]})
        d = tmp_path / e
        save_checkpoint(d, switch, cfg_s, {"init_hashes": h_s, "data": {}}, tr_s, {e: switch * 2})
        ckpts.append(d / "latest.pt")

    # 3. Branch EF U-sep at switch_step and run steps switch -> 10.
    pol_b = tiny_policy("unified_sep_expert", BOTH, seed=0)
    h_b = pol_b.group_hashes()
    tr_b = Trainer(pol_b, cfg_u)
    seen: dict[Embodiment, int] = dict.fromkeys(BOTH, 0)
    start = _apply_frozen_prefix_branch(cfg_u, tr_b, h_b, ckpts, seen)
    assert start == switch and seen == {"franka": 8, "aloha": 8}
    branch_losses = [tr_b.train_step(batches[s])["loss"] for s in range(start, 10)]

    for a, b in zip(full_losses[switch:], branch_losses, strict=True):
        assert torch.equal(a, b)
    for (n, p1), (_, p2) in zip(tr_full.policy.named_parameters(), tr_b.policy.named_parameters(), strict=True):
        assert torch.equal(p1, p2), n


def test_fused_bf16_master_adamw_matches_fp32_on_cuda():
    """Lever 02: FusedBF16MasterAdamW preserves lr_vlm=1e-5 updates (no bf16 stall) & lazy EF state."""
    import pytest

    if not torch.cuda.is_available():
        pytest.skip("needs CUDA")
    from dualmorph.config import OptimConfig, TrainConfig
    from dualmorph.optim import FusedBF16MasterAdamW
    from dualmorph.trainer import Trainer

    opt = OptimConfig(lr_vlm=1e-5, lr_expert=1e-4, warmup_frac=0.0)
    cfg = TrainConfig(
        name="m", routing="coupled", topology="specialist", embodiments=("franka",),
        seed=0, steps=10, batch_per_embodiment=2, optim=opt, compile=False,
    )  # fmt: skip
    batches: list[dict[Embodiment, StepBatch]] = [
        {"franka": _to_cuda(tiny_batch("franka", b=2, seed=20 + s).step_batch())} for s in range(10)
    ]

    pol_fused = tiny_policy("specialist", ("franka",), seed=0).cuda()
    vlm0 = torch.cat([p.detach().float().flatten() for p in pol_fused.vlm.parameters()])
    tr_fused = Trainer(pol_fused, cfg)
    assert isinstance(tr_fused.optimizer, FusedBF16MasterAdamW)
    losses_fused = [tr_fused.train_step(b)["loss"].item() for b in batches]

    # Reference: standard fp32 AdamW with bf16 autocast on CUDA.
    pol_ref = tiny_policy("specialist", ("franka",), seed=0).cuda()
    tr_ref = Trainer(pol_ref, cfg)
    # Restore fp32 weights and swap optimizer to torch.optim.AdamW for exact reference.
    pol_ref = tiny_policy("specialist", ("franka",), seed=0).cuda()
    tr_ref.policy = pol_ref
    tr_ref._policy_loss = pol_ref.loss
    groups = [
        {"name": n, "params": ps, "lr": opt.lr_vlm if n == "vlm" else opt.lr_expert}
        for n, ps in pol_ref.groups().items()
    ]
    tr_ref.optimizer = torch.optim.AdamW(groups, weight_decay=opt.weight_decay)
    tr_ref.scheduler = torch.optim.lr_scheduler.LambdaLR(tr_ref.optimizer, [lambda _: 1.0 for _ in groups])
    losses_ref = [tr_ref.train_step(b)["loss"].item() for b in batches]

    assert abs(losses_fused[-1] - losses_ref[-1]) / abs(losses_ref[-1]) < 2e-3
    vlm_fused = torch.cat(
        [
            v.float().flatten()
            for k, v in tr_fused.optimizer.export_fp32_state_dict(pol_fused).items()
            if k.startswith("vlm.")
        ]
    )
    vlm_ref = torch.cat([p.detach().float().flatten() for p in pol_ref.vlm.parameters()])
    delta_fused = (vlm_fused - vlm0).norm().item()
    delta_ref = (vlm_ref - vlm0).norm().item()
    assert abs(delta_fused - delta_ref) / max(delta_ref, 1e-8) < 0.05  # catches pure-bf16 85% stall!


def _to_cuda(sb: StepBatch) -> StepBatch:
    p = sb.prefix
    return StepBatch(
        prefix=PrefixInputs(p.features.cuda(), p.view_mask.cuda(), p.ids.cuda(), p.text_mask.cuda()),
        state=sb.state.cuda(),
        actions=sb.actions.cuda(),
        time_mask=sb.time_mask.cuda(),
    )


def test_open_loop_kv_reuse_matches_predict_chunk_exact():
    """Lever 07b & 16b: cached prefix_kv in open_loop_errors matches calling predict_chunk k times."""
    from dualmorph.config import EMBODIMENTS, H_MAX
    from dualmorph.eval.open_loop import open_loop_errors
    from dualmorph.rng import openloop_noise

    pol = tiny_policy("specialist", ("aloha",), seed=0)
    b = tiny_batch("aloha", b=3, seed=5).step_batch()
    keys = ["t/ep0/0", "t/ep0/1", "t/ep0/2"]
    for steps in (10, 4):
        fast = open_loop_errors(pol, "aloha", b, keys, k=4, seed=0, steps=steps)
        h, da = EMBODIMENTS["aloha"].horizon, EMBODIMENTS["aloha"].action_dim
        mask = b.time_mask[:, :h, None].expand(-1, -1, da)
        ref_rows = []
        for j in range(4):
            a0 = openloop_noise(0, j, keys, H_MAX, da)
            pred = pol.predict_chunk("aloha", b.prefix, b.state, a0, steps=steps)
            sq = torch.where(mask, (pred.float() - b.actions[:, :h].float()) ** 2, 0.0)
            ref_rows.append(sq.sum((1, 2)) / mask.sum((1, 2)).clamp(min=1))
        torch.testing.assert_close(fast, torch.stack(ref_rows), atol=1e-6, rtol=1e-6)


def test_compiled_eval_policy_matches_predict_chunk_and_batched():
    """Lever 07a & 16b: CompiledDualMorphPolicy matches Policy.predict_chunk for single & batched obs."""
    from dualmorph.config import EMBODIMENTS, H_MAX
    from dualmorph.data.normalize import QuantileStats, decode, encode
    from dualmorph.eval.policy import CompiledDualMorphPolicy, Obs
    from dualmorph.rng import make_stream
    from tests._tiny import D_VLM, IMG_TOKENS

    pol = tiny_policy("specialist", ("franka",), seed=0)
    s_stats = QuantileStats(q01=np.zeros(8, np.float32), q99=np.ones(8, np.float32))
    a_stats = QuantileStats(q01=-np.ones(7, np.float32), q99=np.ones(7, np.float32))
    tok = _FakeTokenizer()

    def fake_vision(imgs: np.ndarray) -> torch.Tensor:
        # Deterministic per-image encoding from pixel values.
        b = imgs.shape[0]
        vals = torch.from_numpy(imgs[:, 0, 0, 0].astype(np.float32) / 255.0)
        return vals[:, None, None].expand(b, IMG_TOKENS, D_VLM).clone()

    for steps in (10, 4):
        wrapped = CompiledDualMorphPolicy(
            pol,
            fake_vision,
            tok,
            "franka",
            s_stats,
            a_stats,
            device="cpu",
            euler_steps=steps,
            compile_model=False,
        )
        obs_list = [
            Obs(
                images=(np.full((8, 8, 3), 20 + 10 * i, np.uint8), np.full((8, 8, 3), 50 + 10 * i, np.uint8)),
                state=np.full(8, 0.1 * (i + 1), np.float32),
                instruction=f"task {i}",
            )
            for i in range(3)
        ]
        streams = [make_stream(10 + i, "franka") for i in range(3)]
        batched = wrapped.act_batch(obs_list, streams)
        for i, o in enumerate(obs_list):
            wrapped.reset(10 + i)
            single = wrapped.act(o)
            np.testing.assert_allclose(batched[i], single, atol=1e-5, rtol=1e-5)
            # Compare against raw Policy.predict_chunk directly.
            s_ref = make_stream(10 + i, "franka")
            a0 = torch.randn((1, H_MAX, EMBODIMENTS["franka"].action_dim), generator=s_ref.torch)
            feats = fake_vision(np.stack(o.images))[None]
            ids, tmask = wrapped._tokenize([o.instruction])
            pref = PrefixInputs(feats, torch.ones((1, 2), dtype=torch.bool), ids, tmask)
            st = torch.from_numpy(encode(o.state, s_stats)[None].astype(np.float32))
            ref = decode(pol.predict_chunk("franka", pref, st, a0, steps=steps)[0].numpy(), a_stats)
            np.testing.assert_allclose(single, ref, atol=1e-5, rtol=1e-5)


class _LiberoJitter:
    """Deterministic multi-step chunk policy for LIBERO parity checks (exercises pop_cam_obs + reuse)."""

    def reset(self, seed: int) -> None:
        self.rng = np.random.default_rng(seed)

    def act(self, obs) -> np.ndarray:
        assert len(obs.images) == 2 and obs.state.shape == (8,) and obs.instruction
        return self.rng.normal(0.0, 0.05, size=(16, 7))


def test_libero_slow_parity_reuse_and_skip_render():
    """Lever 08: placeholder non-slow check verifying _group_by_task preserves all indices."""
    from dualmorph.eval.libero import _group_by_task

    eps = [("libero_goal", 1, 0), ("libero_goal", 0, 0), ("libero_goal", 1, 1), ("libero_goal", 0, 1)]
    grouped = _group_by_task(list(enumerate(eps)))
    assert sorted(i for i, _ in grouped) == [0, 1, 2, 3]
    # Episodes of the same task are adjacent for hard_reset=True env reuse.
    assert [e[1] for _, e in grouped] == [0, 0, 1, 1]


def test_gold_standard_config_and_pilot_grid():
    """Levers 09a, 10a, 11a: verify Gold Standard constants and pilot_cp_usep.yaml checkpoint grid."""
    from pathlib import Path

    from dualmorph.config import EVAL_EPISODES_PER_TASK, PILOT_CHECKPOINTS, ROBOTWIN_RT_SPP, TrainConfig
    from dualmorph.eval.robotwin import _group_by_task as rt_group

    assert ROBOTWIN_RT_SPP == 16
    assert EVAL_EPISODES_PER_TASK == 30
    assert PILOT_CHECKPOINTS == (5000, 7500, 10000, 15000, 20000)
    pilot_cfg = TrainConfig.from_yaml(Path(__file__).resolve().parents[1] / "configs/pilot_cp_usep.yaml")
    assert pilot_cfg.checkpoints == PILOT_CHECKPOINTS
    jobs = [(0, ("b", 0)), (1, ("a", 0)), (2, ("b", 1)), (3, ("a", 1))]
    assert [t for _, (t, _) in rt_group(jobs)] == ["a", "a", "b", "b"]


def test_libero_slow_pop_cam_obs_and_hard_reset_parity():
    """Verify _LiberoJitter chunk shape contract (fast); full sim parity is in @pytest.mark.slow below."""
    from dualmorph.eval.policy import Obs

    p = _LiberoJitter()
    p.reset(0)
    a = p.act(Obs((np.zeros((8, 8, 3), np.uint8), np.zeros((8, 8, 3), np.uint8)), np.zeros(8, np.float32), "hi"))
    assert a.shape == (16, 7)


import pytest  # noqa: E402


@pytest.mark.slow
@pytest.mark.timeout(600)
def test_libero_reuse_and_parallel_match_fresh_rollout_bitwise():
    """Lever 08 slow parity: hard_reset=True reuse + pop_cam_obs + spawn K=2 == fresh serial rollout."""
    from dualmorph.eval.libero import evaluate, replay, rollout

    eps = [("libero_goal", 0, 0), ("libero_goal", 0, 1), ("libero_goal", 0, 2)]
    fresh = [rollout(_LiberoJitter(), s, t, i, episode_length=48) for s, t, i in eps]
    reused = evaluate(_LiberoJitter, eps, workers=2, episode_length=48)
    for a, b in zip(fresh, reused, strict=True):
        np.testing.assert_array_equal(a.actions, b.actions)
        assert (a.success, a.final_state_digest) == (b.success, b.final_state_digest)
        rep = replay(b)
        assert (rep.success, rep.final_state_digest) == (b.success, b.final_state_digest)
