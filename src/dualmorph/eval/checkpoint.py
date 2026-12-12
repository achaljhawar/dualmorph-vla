"""Everything measured on one checkpoint (01a §6): closed-loop success, open-loop error, render-gap penalty.

python -m dualmorph.eval.checkpoint <step_k.pt> <out_dir> [--euler-steps N] [--episodes N] [--only success|open_loop]
    [--all-tasks]   also the RoboTwin tasks outside the main score; needs an out_dir of its own

<out_dir>/success.json     {embodiment: {task: [success of episode 0, 1, ...]}}
<out_dir>/open_loop.json   {embodiment: {"mean", "min", "frames", and for aloha "render_gap"}}
<out_dir>/rollouts/        one file per episode; a rerun skips the finished ones
"""

from __future__ import annotations

import argparse
import functools
import hashlib
import json
import os
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch

from dualmorph.batch import TokenCache, to_step_batch
from dualmorph.config import (
    DATA_ROOTS,
    EVAL_EPISODES_PER_TASK,
    FEATURE_ROOT,
    LIBERO_EVAL_SUITES,
    LIBERO_TASKS_PER_SUITE,
    MAX_INSTRUCTION_TOKENS_BY_EMB,
    OPEN_LOOP_DRAWS,
    OPEN_LOOP_EVERY,
    ROBOTWIN_EVAL_TASKS,
    ROBOTWIN_RT_SPP,
    ROBOTWIN_TASKS,
    SPARK_FEATURE_ROOT,
    Embodiment,
    TrainConfig,
)
from dualmorph.data.features import FeatureCache
from dualmorph.data.heldout import HeldOutSet
from dualmorph.data.normalize import NormStats
from dualmorph.eval.open_loop import open_loop_errors
from dualmorph.eval.policy import BatchPolicy, CompiledDualMorphPolicy
from dualmorph.eval.render_gap import spark_feature_key
from dualmorph.models.policy import Policy
from dualmorph.models.pretrained import load_policy, load_tokenizer
from dualmorph.models.vision import FrozenVision, feature_key

BATCH = 64


class Checkpoint:
    """A step_<k>.pt: weights plus what it takes to run them, with no access to the training data."""

    def __init__(self, path: Path) -> None:
        saved = torch.load(path, map_location="cpu", weights_only=False)
        self.cfg = TrainConfig.model_validate(saved["config"])
        self.step: int = saved["step"]
        self._weights, self._data = saved["policy"], saved["data"]

    @functools.cached_property
    def digest(self) -> str:
        h = hashlib.sha256(self.cfg.config_hash().encode())
        for name in sorted(self._weights):
            h.update(name.encode())
            h.update(self._weights[name].contiguous().view(torch.uint8).numpy())
        return h.hexdigest()[:16]

    def policy(self, device: str) -> Policy:
        policy = load_policy(self.cfg, device)
        policy.load_state_dict(self._weights)
        return policy.eval()

    def stats(self, e: Embodiment) -> tuple[NormStats, NormStats]:
        """(state, action) statistics of the training split."""
        d = self._data[e]
        if "q01" in d["state_stats"]:
            raise ValueError(
                f"{e}: this checkpoint was trained with quantile [q01, q99] normalization, "
                "replaced by mean/std in the 2026-12-12 amendment; it cannot be evaluated here"
            )
        return NormStats(**d["state_stats"]), NormStats(**d["action_stats"])

    def split(self, e: Embodiment) -> str:
        return self._data[e]["split_fingerprint"]


def _write(path: Path, obj: Any) -> None:
    tmp = path.with_suffix(".tmp")
    with tmp.open("w") as f:
        json.dump(obj, f, indent=1)
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(path)


def _claim(out: Path, what: dict[str, Any]) -> None:
    """out holds one evaluation of one checkpoint: rollouts of two must never mix."""
    out.mkdir(parents=True, exist_ok=True)
    manifest = out / "manifest.json"
    if manifest.exists() and json.loads(manifest.read_text()) != what:
        raise ValueError(f"{out} holds another evaluation: {manifest.read_text()}")
    _write(manifest, what)


# --- closed loop --------------------------------------------------------------------------------------


def libero_schedule(episodes: int) -> list[tuple[str, int, int]]:
    return [
        (suite, task, k)
        for suite in LIBERO_EVAL_SUITES
        for task in range(LIBERO_TASKS_PER_SUITE)
        for k in range(episodes)
    ]


def rollout_success(
    policy: BatchPolicy, e: Embodiment, episodes: int, save_dir: Path, all_tasks: bool = False
) -> dict[str, list[bool]]:
    """task -> success of its episodes, in the frozen order shared by every condition."""
    out: dict[str, list[bool]] = {}
    if e == "franka":
        from dualmorph.eval import libero

        for r in libero.evaluate_batched(policy, libero_schedule(episodes), save_dir=save_dir):
            out.setdefault(f"{r.suite}/{r.task_id}", []).append(r.success)
    else:
        from dualmorph.eval import robotwin

        schedule = robotwin.default_eval_schedule(ROBOTWIN_TASKS if all_tasks else ROBOTWIN_EVAL_TASKS, episodes)
        for r in robotwin.evaluate_batched(policy, schedule, save_dir=save_dir):
            out.setdefault(r.task, []).append(r.success)
    return out


# --- open loop ----------------------------------------------------------------------------------------


def heldout_errors(
    policy: Policy, frames: HeldOutSet, features: FeatureCache, tokens: TokenCache, euler_steps: int
) -> np.ndarray:
    """(OPEN_LOOP_DRAWS, n_frames) error of each frame under each fixed noise draw."""
    e: Embodiment = frames.embodiment  # type: ignore[assignment]
    device = next(policy.parameters()).device
    out = []
    for i in range(0, len(frames), BATCH):
        idx = np.arange(i, min(i + BATCH, len(frames)))
        batch = to_step_batch(
            frames.batch(idx, features, compact_views=True),
            None,
            device,
            max_length=MAX_INSTRUCTION_TOKENS_BY_EMB[e],
            token_cache=tokens,
        )
        keys = [frames.keys[j] for j in idx]
        out.append(open_loop_errors(policy, e, batch, keys, OPEN_LOOP_DRAWS, steps=euler_steps).cpu().numpy())
    return np.concatenate(out, axis=1)


def replayed_frames() -> dict[str, int]:
    """Held-out RoboTwin episodes whose recorded actions succeed on the Spark -> frames rendered there."""
    replays = json.loads((SPARK_FEATURE_ROOT / "aloha" / "replays.json").read_text())
    return {name: r["frames"] for name, r in replays.items() if r["success"]}


def open_loop(ck: Checkpoint, policy: Policy, e: Embodiment, tokens: TokenCache, euler_steps: int) -> dict[str, Any]:
    state, action = ck.stats(e)
    frames = HeldOutSet(e, DATA_ROOTS[e], state, action, every=OPEN_LOOP_EVERY)
    if frames.fingerprint != ck.split(e):
        raise ValueError(f"{e}: the held-out split is not the one this checkpoint was trained with")
    err = heldout_errors(policy, frames, FeatureCache(FEATURE_ROOT, e, feature_key()), tokens, euler_steps)
    out = {"mean": float(err.mean()), "min": float(err.min(0).mean()), "frames": len(frames)}
    if e == "aloha":  # the same frames as the Spark renders them, with the same noise
        spark = HeldOutSet(e, DATA_ROOTS[e], state, action, frames=replayed_frames(), every=OPEN_LOOP_EVERY)
        cache = FeatureCache(SPARK_FEATURE_ROOT, e, spark_feature_key())
        on_spark = heldout_errors(policy, spark, cache, tokens, euler_steps)
        column = {k: i for i, k in enumerate(frames.keys)}
        on_dataset = err[:, [column[k] for k in spark.keys]]
        out["render_gap"] = float(on_spark.mean() - on_dataset.mean())
    return out


# --- both ---------------------------------------------------------------------------------------------


def evaluate(
    ckpt: Path,
    out: Path,
    *,
    euler_steps: int = 10,
    episodes: int = EVAL_EPISODES_PER_TASK,
    parts: Sequence[str] = ("open_loop", "success"),
    all_tasks: bool = False,
) -> None:
    """Fill out/ with the results of one checkpoint. Resumable; does nothing once they are all there."""
    ck = Checkpoint(ckpt)
    _claim(
        out,
        {
            "checkpoint": ck.digest,
            "run": ck.cfg.name,
            "step": ck.step,
            "euler_steps": euler_steps,
            "episodes": episodes,
            "spp": ROBOTWIN_RT_SPP,
            "all_tasks": all_tasks,
        },
    )
    todo = [p for p in parts if not (out / f"{p}.json").exists()]
    if not todo:
        return
    model = ck.policy("cuda")
    tokenizer = load_tokenizer()
    for p in model.parameters():  # as trained and as rolled out: bf16 weights, fp32 buffers
        p.data = p.data.to(torch.bfloat16)
    if "open_loop" in todo:
        tokens = TokenCache(tokenizer)
        _write(out / "open_loop.json", {e: open_loop(ck, model, e, tokens, euler_steps) for e in ck.cfg.embodiments})
    if "success" in todo:
        vision = FrozenVision("cuda")
        result = {}
        for e in ck.cfg.embodiments:
            policy = CompiledDualMorphPolicy(model, vision.encode, tokenizer, e, *ck.stats(e), euler_steps=euler_steps)
            result[e] = rollout_success(policy, e, episodes, out / "rollouts" / e, all_tasks)
        _write(out / "success.json", result)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoint", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--euler-steps", type=int, default=10)
    ap.add_argument("--episodes", type=int, default=EVAL_EPISODES_PER_TASK)
    ap.add_argument("--only", choices=("open_loop", "success"))
    ap.add_argument("--all-tasks", action="store_true")
    a = ap.parse_args(argv)
    parts = (a.only,) if a.only else ("open_loop", "success")
    evaluate(a.checkpoint, a.out, euler_steps=a.euler_steps, episodes=a.episodes, parts=parts, all_tasks=a.all_tasks)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
