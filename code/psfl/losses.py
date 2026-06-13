"""Loss terms and regularizers for the baselines."""

import numpy as np
import torch

from .device import get_device


def balanced_ce_weights(y, num_classes):
    """FedeAMC-style class weights: inverse frequency, normalized."""
    counts = np.bincount(y, minlength=num_classes).astype(np.float64)
    counts[counts == 0] = 1.0
    w = counts.sum() / (num_classes * counts)
    return torch.tensor(w, dtype=torch.float32, device=get_device())


def feature_decorr_loss(z):
    """FedDecorr: penalize off-diagonal correlations of normalized features."""
    z = z - z.mean(0, keepdim=True)
    std = z.std(0, keepdim=True) + 1e-8
    zc = z / std
    n = zc.shape[0]
    corr = (zc.t() @ zc) / max(1, n)
    d = corr.shape[0]
    off = corr - torch.diag(torch.diagonal(corr))
    return off.pow(2).sum() / (d * d)
