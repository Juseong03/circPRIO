import torch
import numpy as np
from torch.nn import functional as F


def losses(z, rows, y, train_mask, weight, lam, listwise):
    """z (B, n) scores; rows (B, n) context rows (-1 pad); loss rows = labeled training rows. Class-weighted BCE (+ listwise)."""
    yy = torch.from_numpy(np.where(rows >= 0, y[np.maximum(rows, 0)], -1)).to(z.device)
    use = torch.from_numpy(
        np.where(rows >= 0, train_mask[np.maximum(rows, 0)], False)
    ).to(z.device) & (yy >= 0)
    if not use.any():
        return None
    t = yy.clamp(min=0).float()
    bce = F.binary_cross_entropy_with_logits(z, t, reduction="none")
    bce = (bce * torch.where(t > 0, weight, 1.0))[use].mean()
    if not listwise:
        return bce
    logp = torch.where(use, z, torch.full_like(z, float("-inf"))).log_softmax(-1)
    pos = use & (yy == 1)
    has = pos.any(-1)
    if not has.any():
        return lam * bce
    lw = -torch.logsumexp(
        torch.where(pos, logp, torch.full_like(logp, float("-inf"))), -1
    )[has].mean()
    return lw + lam * bce
