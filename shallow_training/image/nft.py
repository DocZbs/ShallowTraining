"""CFG-free DiffusionNFT objective adapted to Looped-DiT pixel x0 outputs.

Reference: NVlabs/DiffusionNFT cbb14f84b8312b620390dfcbe2fab69c1383b104,
scripts/train_nft_sd3.py, adaptive x0 loss.
No gradients through rewards, sampled endpoints, or old/reference predictions.
"""
import torch


def group_probabilities(rewards, clip=5.0):
    """[prompts, independent seeds]; never normalize across loop depths."""
    if rewards.ndim != 2 or rewards.shape[1] < 2 or clip <= 0:
        raise ValueError('Need at least two independent samples per prompt')
    r = rewards.detach().float()
    if not torch.isfinite(r).all():
        raise ValueError('Nonfinite reward')
    a = (r - r.mean(1, keepdim=True)) / (r.std(1, keepdim=True, unbiased=False) + 1e-4)
    return .5 + .5 * a.clamp(-clip, clip) / clip


def nft_x0_loss(pred, old, endpoint, probability, beta=1.0, advantage_clip=5.0):
    """Positive/implicit-negative reconstruction with detached adaptive weights.

    Looped-DiT time s runs noise -> clean. x_s=s*x+(1-s)*2*eps.
    xhat=x_s+(1-s)*v, so linear mixtures of v yield the same mixtures of xhat.
    This loss uses x0 directly; it does not add the upstream FM 0.05 clamp.
    """
    if beta <= 0 or advantage_clip <= 0:
        raise ValueError('Positive scales required')
    if pred.shape != old.shape or pred.shape != endpoint.shape:
        raise ValueError('Shape mismatch')
    p = probability.detach().float()
    if p.shape != (pred.shape[0],) or not torch.isfinite(p).all() or ((p < 0) | (p > 1)).any():
        raise ValueError('Expected finite per-image probabilities in [0,1]')
    old, endpoint = old.detach().float(), endpoint.detach().float()
    positive = beta * pred.float() + (1-beta) * old
    negative = (1+beta) * old - beta * pred.float()
    dims = tuple(range(1, pred.ndim))
    def reconstruction(x):
        weight = (x.detach().double() - endpoint.double()).abs().mean(dims, keepdim=True).clamp_min(1e-5)
        return ((x-endpoint).square()/weight).mean(dims)
    return (advantage_clip / beta * (p*reconstruction(positive)+(1-p)*reconstruction(negative))).mean()
