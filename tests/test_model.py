"""Model seams (Phase 2): the VLM prefix layer loop, checked against Hugging Face's own forward.

CPU, fp32, a tiny randomly initialised Llama with SmolVLM2's text-model architecture.
"""

import torch

from dualmorph.models.vlm import VLMPrefix
from tests._tiny import tiny_text_model


def test_prefix_kv_matches_hf_forward_under_causal_mask():
    lm = tiny_text_model(layers=3)
    ids = torch.randint(0, 100, (2, 7), generator=torch.Generator().manual_seed(1))
    ref = lm(input_ids=ids, use_cache=True).past_key_values

    prefix = VLMPrefix.from_text_model(lm, n_layers=2)
    causal = torch.ones(7, 7, dtype=torch.bool).tril().expand(2, 7, 7)
    kv = prefix.layers_kv(lm.embed_tokens(ids), attn_mask=causal, positions=torch.arange(7).expand(2, 7))

    assert len(kv) == 2  # only the first n_layers feed the expert
    for layer, (k, v) in enumerate(kv):
        torch.testing.assert_close(k, ref.layers[layer].keys)
        torch.testing.assert_close(v, ref.layers[layer].values)
