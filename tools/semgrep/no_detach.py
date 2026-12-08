import torch


def route_kv(kv, mode):
    # ok: no-detach-in-models
    return kv.detach() if mode == "frozen" else kv


def freeze_(module):
    for p in module.parameters():
        # ok: no-detach-in-models
        p.requires_grad_(False)


@torch.inference_mode()
def predict_chunk(x):
    # ok: no-detach-in-models
    return x.detach()


def forward(x, kv):
    # ruleid: no-detach-in-models
    kv = kv.detach()
    # ruleid: no-detach-in-models
    with torch.no_grad():
        y = x * 2
    # ruleid: no-detach-in-models
    x.requires_grad_(False)
    return y
