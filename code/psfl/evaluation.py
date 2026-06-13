"""Evaluation and metrics (device-aware)."""

import numpy as np
import torch
from torch.utils.data import DataLoader

from .data import IQDataset
from .device import get_device


@torch.no_grad()
def evaluate_by_snr(model, X, y, snr, batch=512):
    """Return overall accuracy and a dict {snr: accuracy}."""
    device = get_device()
    model.eval()
    dl = DataLoader(IQDataset(X, y, np.zeros_like(y)), batch_size=batch)
    preds = []
    for xb, _, _ in dl:
        logits, _, _ = model(xb.to(device), 0.0)
        preds.append(logits.argmax(1).cpu().numpy())
    preds = np.concatenate(preds)
    overall = float((preds == y).mean())
    by_snr = {int(s): float((preds[snr == s] == y[snr == s]).mean())
              for s in sorted(set(snr.tolist()))}
    return overall, by_snr, preds


def per_class_f1(y_true, y_pred, num_classes):
    """Macro-averaged per-class F1."""
    f1s = []
    for c in range(num_classes):
        tp = np.sum((y_pred == c) & (y_true == c))
        fp = np.sum((y_pred == c) & (y_true != c))
        fn = np.sum((y_pred != c) & (y_true == c))
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / (tp + fn) if (tp + fn) else 0.0
        f1s.append(2 * prec * rec / (prec + rec) if (prec + rec) else 0.0)
    return float(np.mean(f1s))


def high_snr_accuracy(preds, y, snr, threshold=0):
    """Accuracy on samples with SNR >= threshold (where PSFL gains are clearest)."""
    hi = snr >= threshold
    return float((preds[hi] == y[hi]).mean()) if hi.any() else float("nan")
