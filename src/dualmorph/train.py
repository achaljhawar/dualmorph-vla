"""Training entry point.
python -m dualmorph.train <config.yaml> [--dry-run] [--resume] [--pair <specialist.yaml> ...]

--dry-run validates the config, the matched-design math, provenance and 1k stratified batches
without touching the GPU or the data (the 3-step model run is tests/test_train_smoke.py, on the GPU).
A real run refuses a dirty tree (untracked files included), then trains with run() into runs/<name>.
--resume continues a run that was interrupted, restarts one that never saved, and leaves a finished one alone.
"""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import queue
import shutil
import subprocess
import sys
import threading
from collections.abc import Callable, Iterator, Mapping
from itertools import islice
from pathlib import Path
from typing import Any, TextIO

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
RUNS = ROOT / "runs"
RESUME_EVERY = 2000  # steps between saves of latest.pt: at most ~15 minutes of training lost to a crash
MIN_FREE_GB = 20  # a run writes ~8 GB, and one U-sep latest.pt takes 6.4 GB twice over while being replaced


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
            project="dualmorph-vla",
            name=cfg.name,
            group=group,
            config={**cfg.model_dump(mode="json"), **prov},
            resume="allow",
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


def _save(obj: Any, dest: Path) -> None:
    """Atomic, and on disk before the rename: a power cut leaves the old file or the new one."""
    tmp = dest.with_suffix(".tmp")
    with tmp.open("wb") as f:
        torch.save(obj, f)
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(dest)


def _weights(step: int, cfg: TrainConfig, meta: Mapping[str, Any], trainer: Trainer) -> dict[str, Any]:
    opt = trainer.optimizer
    fused = isinstance(opt, FusedBF16MasterAdamW)
    policy = opt.export_fp32_state_dict(trainer.policy) if fused else trainer.policy.state_dict()
    return {"step": step, "config": cfg.model_dump(mode="json"), **meta, "policy": policy}


def save_checkpoint(save_dir: Path, step: int, cfg: TrainConfig, meta: Mapping[str, Any], trainer: Trainer) -> None:
    """step_<k>.pt: weights, init hashes and normalization stats, for evaluation (1.2 to 1.6 GB). Kept."""
    _save(_weights(step, cfg, meta, trainer), save_dir / f"step_{step}.pt")


def save_resume_point(
    save_dir: Path, step: int, cfg: TrainConfig, meta: Mapping[str, Any], trainer: Trainer, progress: Mapping[str, Any]
) -> None:
    """latest.pt: also the optimizer, scheduler, RNG streams and the loop's own counters (up to 6.4 GB).
    Deleted when the run finishes: 36 of them would fill the disk."""
    streams = {**trainer.streams, "diag": trainer.diag_stream}
    state = {
        **_weights(step, cfg, meta, trainer),
        "optimizer": trainer.optimizer.state_dict(),
        "scheduler": trainer.scheduler.state_dict(),
        "rng": {n: {"torch": s.torch.get_state(), "np": s.np.bit_generator.state} for n, s in streams.items()},
        "progress": dict(progress),
    }
    _save(state, save_dir / "latest.pt")


def _same_run(ckpt: Mapping[str, Any], cfg: TrainConfig) -> None:
    if ckpt["config"] != cfg.model_dump(mode="json"):
        raise ValueError(f"{cfg.name}: the saved run has another config; give this one another name")


def load_resume_point(
    path: Path, cfg: TrainConfig, meta: Mapping[str, Any], trainer: Trainer
) -> tuple[int, dict[str, Any]]:
    """Restore trainer from latest.pt; returns the step to continue from and the loop's counters."""
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    _same_run(ckpt, cfg)
    if ckpt["init_hashes"] != meta["init_hashes"]:
        raise ValueError(f"{path}: the model is initialised differently now")
    for e, d in ckpt["data"].items():
        if d["split_fingerprint"] != meta["data"][e]["split_fingerprint"]:
            raise ValueError(f"{path}: the {e} data split has changed")
    trainer.policy.load_state_dict(ckpt["policy"])
    trainer.optimizer.load_state_dict(ckpt["optimizer"])  # after the policy: it holds the fp32 master weights
    trainer.scheduler.load_state_dict(ckpt["scheduler"])
    for n, s in {**trainer.streams, "diag": trainer.diag_stream}.items():
        s.torch.set_state(ckpt["rng"][n]["torch"])
        s.np.bit_generator.state = ckpt["rng"][n]["np"]
    trainer.step = int(ckpt["step"])
    return trainer.step, ckpt["progress"]


def _trim_log(path: Path, step: int) -> None:
    """Drop the records of steps that are about to be run again, and a line cut short by a crash."""
    if not path.exists():
        return
    kept = []
    for line in path.read_text().splitlines():
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            continue
        if rec["step"] < step:
            kept.append(line + "\n")
    tmp = path.with_suffix(".tmp")
    tmp.write_text("".join(kept))
    tmp.replace(path)


def _claim(save_dir: Path, cfg: TrainConfig, steps: int, resume: bool) -> tuple[TextIO, bool]:
    """Lock save_dir for this process. Returns the lock and whether the run in it is already finished."""
    save_dir.mkdir(parents=True, exist_ok=True)
    lock = (save_dir / ".lock").open("w")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if not resume and any(p.suffix in (".pt", ".jsonl") for p in save_dir.iterdir()):
        raise FileExistsError(f"{save_dir} already holds a run; pass --resume to continue it")
    final = save_dir / f"step_{steps}.pt"
    if final.exists():
        _same_run(torch.load(final, map_location="cpu", weights_only=False, mmap=True), cfg)
        (save_dir / "latest.pt").unlink(missing_ok=True)
        return lock, True
    free = shutil.disk_usage(save_dir).free / 1e9
    if free < MIN_FREE_GB:
        raise OSError(f"only {free:.0f} GB of disk free; a run needs {MIN_FREE_GB}")
    return lock, False


def run(
    cfg: TrainConfig,
    *,
    device: str = "cuda",
    max_steps: int | None = None,
    log: Callable[[dict[str, Any]], None] | None = None,
    save_dir: Path | None = None,
    dashboard: bool = False,
    resume: bool = False,
    resume_every: int = RESUME_EVERY,
) -> dict[str, Any]:
    """Train cfg for cfg.steps (or max_steps, for smoke runs).

    Step-0 record: init hashes, split fingerprints and provenance (01 §7.6). Every diag_every steps:
    losses, grad norms, clip frequency over the window and the H4 probe on its own batches.
    Records also go to save_dir/log.jsonl and, with dashboard=True, to Trackio.
    With resume=True, continues from save_dir/latest.pt, saved every resume_every steps; the sampler
    position is reproduced by replaying the index batches.
    """
    steps = cfg.steps if max_steps is None else max_steps
    sink = log or (lambda rec: print(json.dumps(rec), flush=True))
    lock: TextIO | None = None
    if save_dir is not None:
        lock, finished = _claim(save_dir, cfg, steps, resume)
        if finished:
            lock.close()
            return {"steps": steps, "already_finished": True}
    log_file: TextIO | None = None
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

    seen: dict[Embodiment, int] = dict.fromkeys(cfg.embodiments, 0)
    clipped: dict[str, torch.Tensor] = {}
    window = start_step = 0
    if save_dir is not None:
        if resume and (save_dir / "latest.pt").exists():
            start_step, progress = load_resume_point(save_dir / "latest.pt", cfg, meta, trainer)
            seen, window = progress["seen"], progress["window"]
            clipped = {k: v.to(device) for k, v in progress["clipped"].items()}
        _trim_log(save_dir / "log.jsonl", start_step)
        log_file = (save_dir / "log.jsonl").open("a")
    emit({"step": start_step, "init_hashes": hashes, "split": split, **prov})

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

    for s in range(start_step):  # skip the training and H4 diagnostic batches drawn before the resume point
        next(order)
        if s % cfg.diag_every == 0:
            next(diag_order)
            next(diag_order)
    guard = NonfiniteGuard(device)
    dump_dir = save_dir or Path(".")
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
            k = step + 1
            if save_dir is not None and k < steps and (k in cfg.checkpoints or k % resume_every == 0):
                guard.check(dump_dir)  # never write a poisoned checkpoint
                if k in cfg.checkpoints:
                    save_checkpoint(save_dir, k, cfg, meta, trainer)
                if k % resume_every == 0:
                    progress = {"seen": dict(seen), "window": window, "clipped": clipped}
                    save_resume_point(save_dir, k, cfg, meta, trainer, progress)
    finally:
        prefetch.close()
    guard.check(dump_dir)
    if max_steps is None:
        expected = {e: cfg.samples_seen(e) for e in cfg.embodiments}
        if seen != expected:
            raise AssertionError(f"sample counters {seen} != expected {expected}")
    if save_dir is not None:
        save_checkpoint(save_dir, steps, cfg, meta, trainer)
        (save_dir / "latest.pt").unlink(missing_ok=True)
    if log_file is not None:
        log_file.close()
    if lock is not None:
        lock.close()
    if board is not None:
        board.close()
    return {"init_hashes": hashes, "seen": seen, "steps": steps}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--pair", nargs="*", default=[], help="specialist configs this unified run is compared with")
    ap.add_argument("--resume", action="store_true", help="continue runs/<name> if it was interrupted")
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
    run(cfg, save_dir=RUNS / cfg.name, dashboard=True, resume=a.resume)
    return 0


if __name__ == "__main__":
    sys.exit(main())
