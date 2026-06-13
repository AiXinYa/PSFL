"""Data loading: RML2016a, synthetic fallback, preprocessing, Dataset."""

import os
import pickle

import numpy as np
import torch
from torch.utils.data import Dataset


class IQDataset(Dataset):
    """IQ samples with task label y and domain (client) label dom."""

    def __init__(self, X, y, dom):
        self.X = torch.as_tensor(X, dtype=torch.float32)
        self.y = torch.as_tensor(y, dtype=torch.long)
        self.dom = torch.as_tensor(dom, dtype=torch.long)

    def __len__(self):
        return self.X.shape[0]

    def __getitem__(self, i):
        return self.X[i], self.y[i], self.dom[i]


def load_rml2016a(path, max_per_class_snr=None):
    """Load RML2016.10a_dict.pkl.

    Returns X[N,2,128] float32, y[N] int64, snr[N] int64, mods (ordered names).
    """
    if not os.path.isfile(path):
        raise FileNotFoundError(
            f"RML2016.10a_dict.pkl not found at: {path}\n"
            f"Provide the real file via --data, or use --synthetic.")
    with open(path, "rb") as f:
        data = pickle.load(f, encoding="latin1")  # py2 pickle -> latin1
    keys = sorted(data.keys(), key=lambda k: (str(k[0]), int(k[1])))
    mods = sorted({str(k[0]) for k in keys})
    mod_to_id = {m: i for i, m in enumerate(mods)}
    Xs, ys, snrs = [], [], []
    for (mod, snr) in keys:
        arr = np.asarray(data[(mod, snr)]).astype(np.float32)
        if max_per_class_snr is not None and arr.shape[0] > max_per_class_snr:
            idx = np.random.choice(arr.shape[0], max_per_class_snr, replace=False)
            arr = arr[idx]
        Xs.append(arr)
        ys.append(np.full(arr.shape[0], mod_to_id[str(mod)], dtype=np.int64))
        snrs.append(np.full(arr.shape[0], int(snr), dtype=np.int64))
    return np.concatenate(Xs), np.concatenate(ys), np.concatenate(snrs), mods


def make_synthetic(n_per_class=600, num_classes=11, length=128, seed=0):
    """Synthetic IQ-like data for pipeline checks only (NOT a RML2016a stand-in)."""
    rng = np.random.default_rng(seed)
    snr_levels = np.arange(-20, 19, 2)
    Xs, ys, snrs = [], [], []
    t = np.arange(length)
    for c in range(num_classes):
        freq = 0.02 + 0.03 * c
        for snr_db in snr_levels:
            n = max(1, n_per_class // len(snr_levels))
            phase = rng.uniform(0, 2 * np.pi, size=(n, 1))
            si = np.cos(2 * np.pi * freq * t + phase)
            sq = np.sin(2 * np.pi * freq * t + phase)
            npow = 1.0 / (10 ** (snr_db / 10.0))
            ni = rng.normal(0, np.sqrt(npow / 2), size=(n, length))
            nq = rng.normal(0, np.sqrt(npow / 2), size=(n, length))
            Xs.append(np.stack([si + ni, sq + nq], 1).astype(np.float32))
            ys.append(np.full(n, c, dtype=np.int64))
            snrs.append(np.full(n, int(snr_db), dtype=np.int64))
    return (np.concatenate(Xs), np.concatenate(ys), np.concatenate(snrs),
            [f"MOD{c}" for c in range(num_classes)])


def normalize_iq(Xtr, Xte):
    """Per-channel standardization using train statistics."""
    mean = Xtr.mean(axis=(0, 2), keepdims=True)
    std = Xtr.std(axis=(0, 2), keepdims=True) + 1e-8
    return (Xtr - mean) / std, (Xte - mean) / std


def split_iid(X, y, snr, test_ratio=0.2, seed=0):
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(y))
    nt = int(len(y) * test_ratio)
    te, tr = idx[:nt], idx[nt:]
    return (X[tr], y[tr], snr[tr]), (X[te], y[te], snr[te])
