"""Training entry point.  python -m dualmorph.train <config.yaml> [--dry-run] [--pair <specialist.yaml> ...]

--dry-run validates the config, the matched-design math, provenance and 1k stratified batches
without touching the GPU or the data (the 3-step model run is tests/test_train_smoke.py, on the GPU).
A real run refuses a dirty tree (untracked files included), then trains with run().
"""

from __future__ import annotations

import argparse
import hashlib
import json
import queue
import subprocess
import sys
import threading
from collections.abc import Callable, Iterator, Mapping, Sequence
from itertools import islice
from pathlib import Path
from typing import Any

import numpy as np
import torch

from dualmorph.config import (
    DATA_ROOTS,
    EMBODIMENTS,
    FEATURE_ROOT,
    H_MAX,
    MAX_INSTRUCTION_TOKENS,
    MAX_INSTRUCTION_TOKENS_BY_EMB,
    N_TRAIN_FRAMES,
    N_VLM_LAYERS,
    Embodiment,
    TrainConfig,
    assert_matched_design,
)
from dualmorph.data.features import FeatureCache
from dualmorph.data.loaders import TrainingSet
from dualmorph.data.sampler import paired_batches
from dualmorph.models.policy import ExpertSpec, Policy, PrefixInputs
from dualmorph.models.vision import VLM_ID, VLM_REVISION, feature_key
from dualmorph.models.vlm import VLMPrefix
from dualmorph.optim import FusedBF16MasterAdamW
from dualmorph.trainer import StepBatch, Trainer

ROOT = Path(__file__).resolve().parents[2]


def _git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=False).stdout.strip()


def provenance(cfg: TrainConfig) -> dict[str, object]:
    lock = ROOT / "uv.lock"
    return {
        "git_sha": _git("rev-parse", "HEAD") or None,
        "dirty": bool(_git("status", "--porcelain")),  # untracked files too: a run may import them
        "config_hash": cfg.config_hash(),
        "uv_lock_hash": hashlib.sha256(lock.read_bytes()).hexdigest()[:16] if lock.exists() else None,
    }


def load_policy(cfg: TrainConfig, device: str | torch.device) -> Policy:
    """SmolVLM2's first N_VLM_LAYERS text layers (fp32 master weights) + fresh experts for cfg."""
    from transformers import AutoModelForImageTextToText

    vlm = AutoModelForImageTextToText.from_pretrained(VLM_ID, revision=VLM_REVISION, dtype=torch.float32)
    prefix = VLMPrefix.from_text_model(vlm.model.text_model, N_VLM_LAYERS)
    return Policy(prefix, cfg.topology, cfg.embodiments, ExpertSpec(), seed=cfg.seed).to(device)


def load_tokenizer() -> Any:
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(VLM_ID, revision=VLM_REVISION)


class TokenCache:
    """Memoises fixed-length tokenisation per unique instruction string (exact match to tokenizer)."""

    def __init__(self, tokenizer: Any) -> None:
        self._tok = tokenizer
        self._cache: dict[tuple[int, str], tuple[torch.Tensor, torch.Tensor]] = {}

    def encode(self, instructions: list[str], max_length: int) -> tuple[torch.Tensor, torch.Tensor]:
        missing = [txt for txt in dict.fromkeys(instructions) if (max_length, txt) not in self._cache]
        if missing:
            tok = self._tok(missing, padding="max_length", truncation=True, max_length=max_length, return_tensors="pt")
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


def _move_step_batch(sb: StepBatch, device: str | torch.device, *, non_blocking: bool = True) -> StepBatch:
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
    return _move_step_batch(cpu_sb, device, non_blocking=True)


class _BatchPrefetcher:
    """Single background worker prefetching CPU batches (exact sampler order) with pinned H2D."""

    def __init__(
        self,
        order: Iterator[dict[str, np.ndarray]],
        total_steps: int,
        build_cpu: Callable[[dict[str, np.ndarray]], dict[Embodiment, StepBatch]],
        device: str | torch.device,
        *,
        maxsize: int = 4,
    ) -> None:
        self._device = device
        self._q: queue.Queue[tuple[dict[str, np.ndarray], dict[Embodiment, StepBatch]] | BaseException | None] = (
            queue.Queue(maxsize=maxsize)
        )
        self._stop = threading.Event()

        def _worker() -> None:
            try:
                for _ in range(total_steps):
                    if self._stop.is_set():
                        return
                    idx = next(order)
                    cpu_batches = build_cpu(idx)
                    while not self._stop.is_set():
                        try:
                            self._q.put((idx, cpu_batches), timeout=0.1)
                            break
                        except queue.Full:
                            continue
            except BaseException as exc:
                self._q.put(exc)
            finally:
                self._q.put(None)

        self._thread = threading.Thread(target=_worker, name="dualmorph-prefetch", daemon=True)
        self._thread.start()

    def next_batch(self) -> tuple[dict[str, np.ndarray], dict[Embodiment, StepBatch]]:
        item = self._q.get()
        if isinstance(item, BaseException):
            raise item
        if item is None:
            raise StopIteration
        idx, cpu_batches = item
        if str(self._device) == "cpu":
            return idx, cpu_batches
        return idx, {e: _move_step_batch(sb, self._device, non_blocking=True) for e, sb in cpu_batches.items()}

    def close(self) -> None:
        self._stop.set()
        while True:
            try:
                self._q.get_nowait()
            except queue.Empty:
                break
        self._thread.join(timeout=5.0)


def dashboard_scalars(rec: Mapping[str, Any]) -> dict[str, float]:
    """A log record flattened for the dashboard: numbers as-is, per-layer lists as <key>/lNN and
    per-batch per-layer lists as <key>/bI/lNN. Strings, flags and dicts stay in log.jsonl only."""
    out: dict[str, float] = {}
    for k, v in rec.items():
        if k == "step" or isinstance(v, bool | str | dict):
            continue
        if isinstance(v, int | float):
            out[k] = float(v)
        elif isinstance(v, list):
            arr = np.asarray(v, dtype=np.float64)
            rows = arr[None] if arr.ndim == 1 else arr
            for i, row in enumerate(rows):
                prefix = k if arr.ndim == 1 else f"{k}/b{i + 1}"
                out |= {f"{prefix}/l{layer:02d}": float(x) for layer, x in enumerate(row)}
    return out


class Dashboard:
    """Live mirror of the run log to Trackio (01 §7.6). log.jsonl stays the source of truth.
    Local by default (view with `trackio show`); set TRACKIO_SPACE_ID to sync to a Hugging Face Space."""

    def __init__(self, cfg: TrainConfig, prov: Mapping[str, object]):
        import trackio

        self._t = trackio
        group = f"{cfg.routing}/{cfg.topology}"
        trackio.init(
            project="dualmorph-vla", name=cfg.name, group=group, config={**cfg.model_dump(mode="json"), **prov}
        )

    def log(self, rec: Mapping[str, Any]) -> None:
        if scalars := dashboard_scalars(rec):
            self._t.log(scalars, step=int(rec["step"]))

    def close(self) -> None:
        self._t.finish()


class NonfiniteGuard:
    """01 §7.6: flags the first step whose loss or grad norms are non-finite, without a per-step host
    sync. check() runs at log steps, before every checkpoint and at the end; on failure it dumps that
    step's batch indices (not the checking step's) and raises."""

    def __init__(self, device: str | torch.device):
        self.first = torch.full((), -1, dtype=torch.long, device=device)
        self.indices: dict[int, dict[str, np.ndarray]] = {}

    def update(self, step: int, out: dict[str, torch.Tensor], idx: dict[str, np.ndarray]) -> None:
        bad = ~torch.isfinite(torch.stack([v.float() for v in out.values()])).all()
        self.first = torch.where(bad & (self.first < 0), torch.full_like(self.first, step), self.first)
        self.indices[step] = idx

    def check(self, dump_dir: Path) -> None:
        first = int(self.first)
        if first >= 0:
            dump_dir.mkdir(parents=True, exist_ok=True)
            torch.save({"step": first, "indices": self.indices[first]}, dump_dir / f"nonfinite_{first}.pt")
            raise FloatingPointError(f"non-finite loss or grad norm at step {first}; its indices are dumped")
        self.indices.clear()


def data_meta(sets: dict[str, TrainingSet]) -> dict[str, dict[str, Any]]:
    """What evaluation needs to decode actions (eval may not import loaders), per embodiment."""
    return {
        e: {
            "split_fingerprint": s.fingerprint,
            "state_stats": {"q01": s.state_stats.q01, "q99": s.state_stats.q99},
            "action_stats": {"q01": s.action_stats.q01, "q99": s.action_stats.q99},
        }
        for e, s in sets.items()
    }


def save_checkpoint(
    save_dir: Path, step: int, cfg: TrainConfig, meta: dict[str, Any], trainer: Trainer, seen: Mapping[Embodiment, int]
) -> Path:
    """Retention policy (disk: ~4.5 GB per U-sep checkpoint with optimizer state):
    step_<k>.pt holds weights, init hashes and normalization stats, for evaluation. latest.pt also
    holds optimizer, scheduler and RNG-stream state plus sample counters, for resuming; the sampler
    position is reproduced by replaying `step` index batches. Both are written atomically."""
    save_dir.mkdir(parents=True, exist_ok=True)
    pol_sd = (
        trainer.optimizer.export_fp32_state_dict(trainer.policy)
        if isinstance(trainer.optimizer, FusedBF16MasterAdamW)
        else trainer.policy.state_dict()
    )
    weights = {"step": step, "config": cfg.model_dump(mode="json"), **meta, "policy": pol_sd}
    streams = {**trainer.streams, "diag": trainer.diag_stream}
    resume = {
        **weights,
        "optimizer": trainer.optimizer.state_dict(),
        "scheduler": trainer.scheduler.state_dict(),
        "rng": {n: {"torch": s.torch.get_state(), "np": s.np.bit_generator.state} for n, s in streams.items()},
        "seen": dict(seen),
    }
    path = save_dir / f"step_{step}.pt"
    for obj, dest in ((weights, path), (resume, save_dir / "latest.pt")):
        tmp = dest.with_suffix(".tmp")
        torch.save(obj, tmp)
        tmp.replace(dest)
    return path


def _load_group_opt_state(trainer: Trainer, group_name: str, src_opt: dict[str, Any]) -> None:
    """Copy one param group's optimizer state from a frozen-prefix checkpoint into trainer."""
    if isinstance(trainer.optimizer, FusedBF16MasterAdamW):
        if "groups" not in src_opt or group_name not in src_opt["groups"]:
            raise ValueError(f"source optimizer state missing fused group {group_name!r}")
        trainer.optimizer.load_group_state(group_name, src_opt["groups"][group_name])
        return
    # Standard CPU torch.optim.AdamW: align param IDs by group index order.
    src_g = next((g for g in src_opt["param_groups"] if g.get("name") == group_name), None)
    dst_g = next((g for g in trainer.optimizer.param_groups if g.get("name") == group_name), None)
    if src_g is None or dst_g is None:
        raise ValueError(f"group {group_name!r} missing from source or destination optimizer")
    for src_pid, dst_p in zip(src_g["params"], dst_g["params"], strict=True):
        if src_pid in src_opt["state"]:
            trainer.optimizer.state[dst_p] = {
                k: v.to(dst_p.device).clone() if isinstance(v, torch.Tensor) else v
                for k, v in src_opt["state"][src_pid].items()
            }


def _apply_frozen_prefix_branch(
    cfg: TrainConfig,
    trainer: Trainer,
    hashes: Mapping[str, str],
    branch_paths: Sequence[Path],
    seen: dict[Embodiment, int],
) -> int:
    """Lever 05: initialize a run at step=k from matching frozen-prefix specialist checkpoint(s).

    Valid for:
      - EF U-sep branched at step <= switch_step from [ef_sf/latest.pt, ef_sa/latest.pt];
      - FZ specialist branched at step <= switch_step from [ef_specialist/latest.pt].
    Checks exact seed, optim, steps, and init hashes so the trajectory is bitwise identical.
    """
    if not branch_paths:
        return 0
    if cfg.routing == "coupled":
        raise ValueError("branch_from is only valid for frozen or expert_first runs before switch_step")
    ckpts = [torch.load(p, map_location="cpu", weights_only=False) for p in branch_paths]
    step = int(ckpts[0]["step"])
    if cfg.routing == "expert_first" and step > cfg.switch_step:
        raise ValueError(f"branch checkpoint step {step} exceeds switch_step {cfg.switch_step}")
    pol_sd = trainer.policy.state_dict()
    covered: set[Embodiment] = set()
    for ckpt in ckpts:
        src_cfg = TrainConfig.model_validate(ckpt["config"])
        if int(ckpt["step"]) != step:
            raise ValueError(f"mismatched branch checkpoint steps: {ckpt['step']} vs {step}")
        if src_cfg.routing == "coupled":
            raise ValueError("cannot branch from a coupled run (VLM was already modified)")
        if src_cfg.routing == "expert_first" and step > src_cfg.switch_step:
            raise ValueError(f"source expert_first checkpoint step {step} > source switch_step {src_cfg.switch_step}")
        if (src_cfg.seed, src_cfg.steps, src_cfg.batch_per_embodiment, src_cfg.optim) != (
            cfg.seed,
            cfg.steps,
            cfg.batch_per_embodiment,
            cfg.optim,
        ):
            raise ValueError("branch checkpoint optimization/seed mismatch")
        if ckpt["init_hashes"]["vlm"] != hashes["vlm"]:
            raise ValueError("branch checkpoint VLM init hash mismatch")
        for e in src_cfg.embodiments:
            if e not in cfg.embodiments or e in covered:
                raise ValueError(f"unexpected or duplicate embodiment {e!r} in branch_from")
            gname = f"expert_{e}"
            if ckpt["init_hashes"].get(gname) != hashes.get(gname):
                raise ValueError(f"init hash mismatch for {gname}")
            # Copy expert trunk + stem weights from source checkpoint.
            for k, v in ckpt["policy"].items():
                if k.startswith((f"trunks.{e}.", f"stems.{e}.")):
                    pol_sd[k] = v.to(pol_sd[k].device, dtype=pol_sd[k].dtype)
            trainer.streams[e].torch.set_state(ckpt["rng"][e]["torch"])
            trainer.streams[e].np.bit_generator.state = ckpt["rng"][e]["np"]
            seen[e] = int(ckpt["seen"][e])
            covered.add(e)
    if covered != set(cfg.embodiments):
        raise ValueError(f"branch_from covered {sorted(covered)}, expected {sorted(cfg.embodiments)}")
    trainer.policy.load_state_dict(pol_sd)
    for ckpt in ckpts:
        src_cfg = TrainConfig.model_validate(ckpt["config"])
        for e in src_cfg.embodiments:
            _load_group_opt_state(trainer, f"expert_{e}", ckpt["optimizer"])
    # Restore scheduler epoch identically to stepping `step` times (avoids step-before-opt warning).
    trainer.step = step
    trainer.scheduler.last_epoch = step
    for g, base_lr, lam in zip(
        trainer.optimizer.param_groups, trainer.scheduler.base_lrs, trainer.scheduler.lr_lambdas, strict=True
    ):
        g["lr"] = base_lr * lam(step)
    trainer.scheduler._last_lr = [g["lr"] for g in trainer.optimizer.param_groups]
    return step


def run(
    cfg: TrainConfig,
    *,
    device: str = "cuda",
    max_steps: int | None = None,
    log: Callable[[dict[str, Any]], None] | None = None,
    save_dir: Path | None = None,
    dashboard: bool = False,
    branch_from: Sequence[Path] | None = None,
) -> dict[str, Any]:
    """Train cfg for cfg.steps (or max_steps, for smoke runs).

    Step-0 record: init hashes, split fingerprints and provenance (01 §7.6). Every diag_every steps:
    losses, grad norms, clip frequency over the window and the H4 probe on its own batches.
    Records also go to save_dir/log.jsonl and, with dashboard=True, to Trackio.
    """
    sink = log or (lambda rec: print(json.dumps(rec), flush=True))
    log_file = None
    if save_dir is not None:
        save_dir.mkdir(parents=True, exist_ok=True)
        log_file = (save_dir / "log.jsonl").open("a")

    prov = provenance(cfg)
    board = Dashboard(cfg, prov) if dashboard else None

    def emit(rec: dict[str, Any]) -> None:
        sink(rec)
        if log_file is not None:
            log_file.write(json.dumps(rec) + "\n")
            log_file.flush()
        if board is not None:
            board.log(rec)

    policy = load_policy(cfg, device)
    hashes = policy.group_hashes()  # hash exact fp32 init before Trainer sets GPU bf16 param views
    trainer = Trainer(policy, cfg)
    sets = {e: TrainingSet(e, DATA_ROOTS[e]) for e in cfg.embodiments}
    meta = {"init_hashes": hashes, "data": data_meta(sets)}
    split = {e: s.fingerprint for e, s in sets.items()}
    emit({"step": 0, "init_hashes": hashes, "split": split, **prov})

    caches = {e: FeatureCache(FEATURE_ROOT, e, feature_key()) for e in cfg.embodiments}
    sizes = {e: len(sets[e]) for e in cfg.embodiments}
    order = paired_batches(sizes, cfg.seed, cfg.batch_per_embodiment)
    diag_order = paired_batches(sizes, cfg.seed, cfg.batch_per_embodiment, stream="diag")
    tokenizer = load_tokenizer()
    tok_cache = TokenCache(tokenizer)
    use_cuda = torch.device(device).type == "cuda"

    def load_cpu(idx: dict[str, np.ndarray]) -> dict[Embodiment, StepBatch]:
        return {
            e: to_step_batch(
                sets[e].batch(idx[e], caches[e], compact_views=True),
                tokenizer,
                "cpu",
                max_length=MAX_INSTRUCTION_TOKENS_BY_EMB[e],
                token_cache=tok_cache,
                pin=use_cuda,
            )
            for e in cfg.embodiments
        }

    def load(idx: dict[str, np.ndarray]) -> dict[Embodiment, StepBatch]:
        return {
            e: to_step_batch(
                sets[e].batch(idx[e], caches[e], compact_views=True),
                tokenizer,
                device,
                max_length=MAX_INSTRUCTION_TOKENS_BY_EMB[e],
                token_cache=tok_cache,
                pin=use_cuda,
            )
            for e in cfg.embodiments
        }

    seen: dict[Embodiment, int] = dict.fromkeys(cfg.embodiments, 0)
    start_step = _apply_frozen_prefix_branch(cfg, trainer, hashes, branch_from or (), seen)
    for s in range(start_step):  # a full run would have drawn these training and H4 diagnostic batches
        next(order)
        if s % cfg.diag_every == 0:
            next(diag_order)
            next(diag_order)
    guard = NonfiniteGuard(device)
    dump_dir = save_dir or Path(".")
    clipped: dict[str, torch.Tensor] = {}
    window = 0
    steps = cfg.steps if max_steps is None else max_steps
    prefetch = _BatchPrefetcher(order, max(0, steps - start_step), load_cpu, device)
    try:
        for step in range(start_step, steps):
            diag_step = step % cfg.diag_every == 0
            h4: dict[str, torch.Tensor] = {}
            if diag_step:  # probe at the weights this step starts from, on the diagnostic stream's batches
                d1, d2 = load(next(diag_order)), load(next(diag_order))
                h4 = trainer.probe({e: (d1[e], d2[e]) for e in cfg.embodiments})
            idx, step_batches = prefetch.next_batch()
            out = trainer.train_step(step_batches)
            for e in cfg.embodiments:
                seen[e] += len(idx[e])
            guard.update(step, out, idx)
            for k, v in out.items():
                if k.startswith("clipped_"):
                    clipped[k] = clipped.get(k, torch.zeros_like(v)) + v
            window += 1
            if diag_step or step == steps - 1:
                guard.check(dump_dir)
                rec = {k: float(v) for k, v in out.items() if not k.startswith("clipped_")}
                rec |= {k.replace("clipped_", "clip_frac_"): float(v) / window for k, v in clipped.items()}
                rec |= {k: v.tolist() for k, v in h4.items()}
                emit({"step": step, **rec})
                clipped, window = {}, 0
            if save_dir is not None and step + 1 in cfg.checkpoints:
                guard.check(dump_dir)  # never write a poisoned checkpoint
                save_checkpoint(save_dir, step + 1, cfg, meta, trainer, seen)
    finally:
        prefetch.close()
    guard.check(dump_dir)
    if max_steps is None:
        expected = {e: cfg.samples_seen(e) for e in cfg.embodiments}
        if seen != expected:
            raise AssertionError(f"sample counters {seen} != expected {expected}")
    if save_dir is not None:
        save_checkpoint(save_dir, steps, cfg, meta, trainer, seen)
    if log_file is not None:
        log_file.close()
    if board is not None:
        board.close()
    return {"init_hashes": hashes, "seen": seen, "steps": steps}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--pair", nargs="*", default=[], help="specialist configs this unified run is compared with")
    ap.add_argument(
        "--branch-from",
        nargs="*",
        default=[],
        help="frozen-prefix latest.pt checkpoint(s) to branch from at switch_step (Lever 05)",
    )
    a = ap.parse_args(argv)

    cfg = TrainConfig.from_yaml(a.config)
    for p in a.pair:
        assert_matched_design(cfg, TrainConfig.from_yaml(p))
    prov = provenance(cfg)
    report = {
        "name": cfg.name,
        "routing": cfg.routing,
        "topology": cfg.topology,
        "samples_per_embodiment": {e: cfg.samples_seen(e) for e in cfg.embodiments},
        "horizons": {e: EMBODIMENTS[e].horizon for e in cfg.embodiments},
        "h_max": H_MAX,
        "switch_step": cfg.switch_step if cfg.routing == "expert_first" else None,
        "paired_with": a.pair,
        **prov,
    }
    print(json.dumps(report, indent=2))
    if a.dry_run:
        # 01 §7.5: every one of 1k steps holds exactly batch_per_embodiment frames of each embodiment.
        sizes = {e: N_TRAIN_FRAMES[e] for e in cfg.embodiments}
        for step in islice(paired_batches(sizes, cfg.seed, cfg.batch_per_embodiment), 1000):
            if {e: len(i) for e, i in step.items()} != dict.fromkeys(cfg.embodiments, cfg.batch_per_embodiment):
                raise AssertionError(f"unstratified batch: { {e: len(i) for e, i in step.items()} }")
        return 0
    if prov["dirty"] or prov["git_sha"] is None:
        print("refusing to train: commit first (dirty tree or no commit)", file=sys.stderr)
        return 2
    run(cfg, save_dir=ROOT / "runs" / cfg.name, dashboard=True, branch_from=[Path(p) for p in a.branch_from])
    return 0


if __name__ == "__main__":
    sys.exit(main())
