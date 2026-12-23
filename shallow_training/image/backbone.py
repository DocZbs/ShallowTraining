from __future__ import annotations

import hashlib

import torch
from looped_dit.pipeline import load_model


def load_backbone(path, device):
    # Keep trainable master weights FP32. Autocast applies at execution time.
    model, cfg = load_model(path, device, dtype=torch.float32)
    if not model.share_loop_weights:
        raise ValueError("Training requires shared loop weights")
    for block in model.loop_blocks(1):
        block.requires_grad_(True)
    return model, cfg


def state_digest(model, trainable):
    h = hashlib.sha256()
    for name, p in model.named_parameters():
        if p.requires_grad == trainable:
            h.update(name.encode())
            h.update(p.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def core_state(model):
    return {n:p.detach().cpu().clone() for n,p in model.named_parameters() if p.requires_grad}


def apply_core(model, state):
    expected = {n for n,p in model.named_parameters() if p.requires_grad}
    if set(state) != expected:
        raise ValueError('Core keys differ from trainable parameters')
    with torch.no_grad():
        for n,p in model.named_parameters():
            if n in state:
                p.copy_(state[n])
