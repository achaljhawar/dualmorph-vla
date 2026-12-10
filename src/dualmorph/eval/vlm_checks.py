"""What fine-tuning did to the VLM, and whether that can be measured at all (01a §5 exploratory, §6, §7).

python -m dualmorph.eval.vlm_checks <step_k.pt> <out.json>

Run on the pilot's last checkpoint before the matrix (the floor checks), and on matrix checkpoints after it.
Every number is given for the pretrained VLM and for the checkpoint's:
  pope, gqa   accuracy against the best constant answer. A benchmark that the pretrained VLM does not beat
              by FLOOR_POINTS says nothing about retention.
  probe       AUC of a linear "gripper closed" probe, within one robot and across robots. If transfer is
              near 0.5 for the pretrained VLM, probe transfer is not interpreted.
  cka         similarity of each layer's input between the two.
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch
from scipy.stats import rankdata

from dualmorph.batch import TokenCache, to_step_batch
from dualmorph.config import DATA_ROOTS, FEATURE_ROOT, MAX_INSTRUCTION_TOKENS_BY_EMB, Embodiment
from dualmorph.data.features import FeatureCache
from dualmorph.data.heldout import HeldOutSet
from dualmorph.eval.checkpoint import Checkpoint
from dualmorph.models.policy import Policy
from dualmorph.models.pretrained import load_policy, load_tokenizer
from dualmorph.models.vision import VLM_ID, VLM_REVISION, feature_key
from dualmorph.models.vlm import VLMPrefix, copy_into

FLOOR_POINTS = 15.0
PROBE_EVERY = 8  # held-out frames used: every 8th
GRIPPERS: dict[str, tuple[Embodiment, int]] = {  # name -> whose state, and which entry
    "franka": ("franka", 6),
    "aloha_left": ("aloha", 6),
    "aloha_right": ("aloha", 13),
}

# --- visual question answering ------------------------------------------------------------------------


def normalize_answer(text: str) -> str:
    words = re.sub(r"[^a-z0-9 ]", " ", text.lower()).split()
    return " ".join(w for w in words if w not in ("a", "an", "the"))


def accuracy(answers: Sequence[str], truth: Sequence[str]) -> dict[str, float | bool]:
    """In percent, next to what always giving the most common true answer would score."""
    got, want = [normalize_answer(a) for a in answers], [normalize_answer(t) for t in truth]
    score = 100 * float(np.mean([g == w for g, w in zip(got, want, strict=True)]))
    chance = 100 * Counter(want).most_common(1)[0][1] / len(want)
    return {"accuracy": score, "chance": chance, "above_floor": score - chance >= FLOOR_POINTS}


def _questions() -> dict[str, list[tuple[Any, str, str]]]:
    """benchmark -> (image, question, answer)."""
    from datasets import load_dataset

    pope = load_dataset("lmms-lab/POPE", "Full", split="adversarial")
    gqa = load_dataset("lmms-lab/GQA", "testdev_balanced_instructions", split="testdev")
    images = load_dataset("lmms-lab/GQA", "testdev_balanced_images", split="testdev")
    by_id = {x["id"]: x["image"] for x in images}  # type: ignore[index]
    step = len(gqa) // 1000  # type: ignore[arg-type]
    thinned = [gqa[i * step] for i in range(1000)]  # type: ignore[index]
    return {
        "pope": [(x["image"], x["question"], x["answer"]) for x in pope],  # type: ignore[index]
        "gqa": [(by_id[x["imageId"]], x["question"], x["answer"]) for x in thinned],
    }


@torch.inference_mode()
def _answer(vlm: Any, processor: Any, questions: Sequence[tuple[Any, str, str]], batch: int = 32) -> list[str]:
    out = []
    for i in range(0, len(questions), batch):
        chunk = questions[i : i + batch]
        prompts = [
            processor.apply_chat_template(
                [
                    {
                        "role": "user",
                        "content": [
                            {"type": "image"},
                            {"type": "text", "text": f"{q} Answer with a single word or phrase."},
                        ],
                    }
                ],
                add_generation_prompt=True,
            )
            for _, q, _ in chunk
        ]
        images = [[im.convert("RGB")] for im, _, _ in chunk]
        x: Any = processor(text=prompts, images=images, padding=True, return_tensors="pt")
        x = x.to(torch.device("cuda"), dtype=torch.bfloat16)
        ids = vlm.generate(**x, max_new_tokens=8, do_sample=False)
        out += processor.batch_decode(ids[:, x["input_ids"].shape[1] :], skip_special_tokens=True)
    return out


def vqa(prefixes: Mapping[str, VLMPrefix]) -> dict[str, dict[str, Any]]:
    """The full 32-layer SmolVLM2 with the first 16 layers replaced by each prefix's."""
    from transformers import AutoModelForImageTextToText, AutoProcessor

    processor: Any = AutoProcessor.from_pretrained(VLM_ID, revision=VLM_REVISION)
    processor.image_processor.do_image_splitting = False  # one 512 x 512 view, as the policy sees
    processor.tokenizer.padding_side = "left"
    questions = _questions()
    out: dict[str, dict[str, Any]] = {}
    for name, prefix in prefixes.items():
        vlm: Any = AutoModelForImageTextToText.from_pretrained(VLM_ID, revision=VLM_REVISION, dtype=torch.bfloat16)
        copy_into(prefix, vlm.model.text_model)
        vlm.to("cuda").eval()
        out[name] = {
            benchmark: accuracy(_answer(vlm, processor, qs), [a for _, _, a in qs])
            for benchmark, qs in questions.items()
        }
        del vlm
    return out


# --- hidden states ------------------------------------------------------------------------------------


@torch.inference_mode()
def hidden_states(policy: Policy, frames: HeldOutSet, tokens: TokenCache, batch: int = 64) -> np.ndarray:
    """(layers, frames, d): each layer's input, averaged over the prefix's valid tokens."""
    e: Embodiment = frames.embodiment  # type: ignore[assignment]
    device = next(policy.parameters()).device
    features = FeatureCache(FEATURE_ROOT, e, feature_key())
    seen: list[torch.Tensor] = []
    hooks = [
        layer.input_layernorm.register_forward_pre_hook(lambda _, x: seen.append(x[0]))  # type: ignore[union-attr]
        for layer in policy.vlm.layers
    ]
    out = []
    try:
        for i in range(0, len(frames), batch):
            b = to_step_batch(
                frames.batch(np.arange(i, min(i + batch, len(frames))), features, compact_views=True),
                None,
                device,
                max_length=MAX_INSTRUCTION_TOKENS_BY_EMB[e],
                token_cache=tokens,
            )
            seen.clear()
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                _, valid = policy.prefix_kv(b.prefix)
            w = valid[..., None].float() / valid.sum(1)[:, None, None]
            out.append(torch.stack([(h.float() * w).sum(1) for h in seen]).cpu().numpy())
    finally:
        for h in hooks:
            h.remove()
    return np.concatenate(out, axis=1)


def auc(scores: np.ndarray, positive: np.ndarray) -> float:
    """Chance that a positive example outscores a negative one."""
    n_pos, n_neg = int(positive.sum()), int((~positive).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    ranks = rankdata(scores)
    return float((ranks[positive].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def fit_probe(x: np.ndarray, y: np.ndarray, ridge: float = 1.0) -> np.ndarray:
    """Ridge regression of +/-1 labels on standardized features; returns the weights."""
    t = np.where(y, 1.0, -1.0) - np.where(y, 1.0, -1.0).mean()
    return np.linalg.solve(x.T @ x / len(x) + ridge * np.eye(x.shape[1]), x.T @ t / len(x))


def _standardize(x: np.ndarray) -> np.ndarray:
    return (x - x.mean(0)) / (x.std(0) + 1e-6)


def probes(
    hidden: Mapping[Embodiment, np.ndarray],
    closed: Mapping[str, np.ndarray],
    first_half: Mapping[Embodiment, np.ndarray],
) -> dict[str, float]:
    """ "<trained on>-><tested on>" -> AUC. Within one robot, train and test use different episodes. Each
    robot's features are standardized by themselves: its cameras alone shift them."""
    x = {e: _standardize(h.astype(np.float64)) for e, h in hidden.items()}
    out = {}
    for a, (ea, _) in GRIPPERS.items():
        half = first_half[ea]
        w = fit_probe(x[ea][half], closed[a][half])
        out[f"{a}->{a}"] = auc(x[ea][~half] @ w, closed[a][~half])
        w = fit_probe(x[ea], closed[a])
        for b, (eb, _) in GRIPPERS.items():
            if ea != eb:
                out[f"{a}->{b}"] = auc(x[eb] @ w, closed[b])
    return out


def cka(x: np.ndarray, y: np.ndarray) -> float:
    """Linear centered kernel alignment of two (frames, d) representations of the same frames."""
    x, y = x - x.mean(0), y - y.mean(0)
    return float(np.linalg.norm(y.T @ x) ** 2 / (np.linalg.norm(x.T @ x) * np.linalg.norm(y.T @ y)))


def representation(policies: Mapping[str, Policy], ck: Checkpoint) -> dict[str, Any]:
    tokens = TokenCache(load_tokenizer())
    embodiments: tuple[Embodiment, ...] = ("franka", "aloha")
    closed: dict[str, np.ndarray] = {}
    first_half: dict[Embodiment, np.ndarray] = {}
    hidden: dict[str, dict[Embodiment, np.ndarray]] = {name: {} for name in policies}
    for e in embodiments:
        frames = HeldOutSet(e, DATA_ROOTS[e], *ck.stats(e), every=PROBE_EVERY)
        state = frames.batch(np.arange(len(frames)))["state"]  # normalized: below 0 is the closed half
        closed |= {g: state[:, i] < 0 for g, (owner, i) in GRIPPERS.items() if owner == e}
        episodes = [k.rsplit("/", 1)[0] for k in frames.keys]
        order = {k: i for i, k in enumerate(dict.fromkeys(episodes))}
        first_half[e] = np.array([order[k] % 2 == 0 for k in episodes])
        for name, policy in policies.items():
            hidden[name][e] = hidden_states(policy, frames, tokens)
    out: dict[str, Any] = {
        "closed_share": {g: float(y.mean()) for g, y in closed.items()},
        "probe": {n: probes({e: h[-1] for e, h in hs.items()}, closed, first_half) for n, hs in hidden.items()},
    }
    before, after = hidden["pretrained"], hidden["checkpoint"]
    out["cka"] = {e: [cka(b, a) for b, a in zip(before[e], after[e], strict=True)] for e in embodiments}
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoint", type=Path, help="a checkpoint trained on both robots")
    ap.add_argument("out", type=Path)
    a = ap.parse_args(argv)
    ck = Checkpoint(a.checkpoint)
    policies = {"pretrained": load_policy(ck.cfg, "cuda").eval(), "checkpoint": ck.policy("cuda")}
    out = {"run": ck.cfg.name, "step": ck.step, **representation(policies, ck)}
    prefixes = {n: p.vlm.cpu() for n, p in policies.items()}
    out["vqa"] = vqa(prefixes)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
