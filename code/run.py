#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
PSFL experiments (CPU edition) — paper-grade Dirichlet study + ablation.

Implements the reviewer-requested experiments for
"Personalization Suppressed Federated Learning for Robust Recognition
with Heterogeneous Data" (IEEE TIFS):

  R3-2  Dirichlet Dir(alpha) non-IID partitioning, comparing PSFL against the
        FULL baseline set used in the paper's Fig. 8:
            FL, FedeAMC, FedProx, FedBN, FedDecorr, FedPAC, PSFL, PSFL-BCE
        Outputs BOTH an Acc-vs-SNR curve (per alpha, like Fig. 8/9) AND an
        alpha-vs-Acc summary, plus paper-ready CSVs.
        Partition dimension is selectable: --partition_by {label, snr}.

  R3-3  Ablation isolating the adversarial mechanism:
            fedavg | no_disc | no_grl | psfl

Baselines (all share the same F/T backbone for fairness):
  FL        : standard FedAvg, task CE only.
  FedeAMC   : FedAvg + balanced CE (class-frequency weighted) [Wang et al.].
  FedProx   : FedAvg + proximal term mu/2 ||w - w_global||^2 [Li et al.].
  FedBN     : FedAvg but BatchNorm params/buffers kept LOCAL (not aggregated).
  FedDecorr : FedAvg + feature-decorrelation regularizer [Shi et al., ICLR'23].
  FedPAC    : shared feature extractor aggregated globally; per-client classifier
              head kept local (SIMPLIFIED) [Xu et al., ICLR'23].
  PSFL      : full adversarial personalization suppression (GRL).
  PSFL-BCE  : PSFL with the task loss replaced by FedeAMC's balanced CE.

CPU-only. Defaults are sized for CPU; scale up via flags (see README).

Quick check (synthetic, ~1-2 min):
  python run.py --quick

Full Dirichlet study on real data:
  python run.py --experiment dirichlet --data ./RML2016.10a_dict.pkl \
      --methods FL FedeAMC FedProx FedBN FedDecorr FedPAC PSFL PSFL-BCE \
      --alphas 0.1 0.5 1.0 --partition_by label \
      --clients 10 --rounds 30 --seeds 0 1 2 --out ./psfl_out --verbose

Ablation:
  python run.py --experiment ablation --data ./RML2016.10a_dict.pkl \
      --configs fedavg no_disc no_grl psfl --clients 10 --rounds 30 \
      --ablation_alpha 0.1 --seeds 0 1 2 --out ./psfl_out
"""

import argparse
import copy
import csv
import os
import pickle
import time
from collections import defaultdict

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.autograd import Function
from torch.utils.data import DataLoader, Dataset

torch.set_num_threads(max(1, min(4, os.cpu_count() or 1)))
DEVICE = torch.device("cpu")

PSFL_METHODS = {"PSFL", "PSFL-BCE"}
BCE_METHODS = {"FedeAMC", "PSFL-BCE"}


def set_seed(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)


# --------------------------- Gradient Reversal ------------------------------
class _GradReverse(Function):
    @staticmethod
    def forward(ctx, x, lambd):
        ctx.lambd = lambd
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output):
        return grad_output.neg() * ctx.lambd, None


def grad_reverse(x, lambd=1.0):
    return _GradReverse.apply(x, lambd)


# ------------------------------- Networks -----------------------------------
class FeatureExtractor(nn.Module):
    def __init__(self, in_ch=2):
        super().__init__()
        self.conv1 = nn.Conv1d(in_ch, 64, kernel_size=3, stride=2, padding=1)
        self.bn1 = nn.BatchNorm1d(64)
        self.conv2 = nn.Conv1d(64, 64, kernel_size=5, stride=1, padding=2)
        self.bn2 = nn.BatchNorm1d(64)
        self.conv3 = nn.Conv1d(64, 64, kernel_size=5, stride=1, padding=2)
        self.bn3 = nn.BatchNorm1d(64)
        self.pool = nn.AvgPool1d(kernel_size=5, stride=5)

    def forward(self, x):
        x = self.bn1(F.relu(self.conv1(x)))
        x = self.bn2(F.relu(self.conv2(x)))
        x = self.bn3(F.relu(self.conv3(x)))
        x = self.pool(x)
        return torch.flatten(x, 1)

    @torch.no_grad()
    def feat_dim(self, in_ch=2, length=128):
        was = self.training
        self.eval()
        d = self.forward(torch.zeros(1, in_ch, length)).shape[1]
        self.train(was)
        return d


class TaskNetwork(nn.Module):
    def __init__(self, in_dim, num_classes, hidden=128):
        super().__init__()
        self.fc1 = nn.Linear(in_dim, hidden)
        self.fc2 = nn.Linear(hidden, hidden)
        self.fc3 = nn.Linear(hidden, num_classes)

    def forward(self, z):
        z = F.relu(self.fc1(z))
        z = F.relu(self.fc2(z))
        return self.fc3(z)


class DistributionNetwork(nn.Module):
    def __init__(self, in_dim, num_domains, hidden=128):
        super().__init__()
        self.fc1 = nn.Linear(in_dim, hidden)
        self.fc2 = nn.Linear(hidden, num_domains)

    def forward(self, z, grl_lambda):
        z = grad_reverse(z, grl_lambda)
        z = F.relu(self.fc1(z))
        return self.fc2(z)


class Model(nn.Module):
    def __init__(self, num_classes, num_domains, in_ch=2, length=128,
                 use_disc=True):
        super().__init__()
        self.F = FeatureExtractor(in_ch)
        d = self.F.feat_dim(in_ch, length)
        self.feat_dim_val = d
        self.T = TaskNetwork(d, num_classes)
        self.use_disc = use_disc
        self.D = DistributionNetwork(d, num_domains) if use_disc else None

    def forward(self, x, grl_lambda=1.0):
        z = self.F(x)
        task_logits = self.T(z)
        dom_logits = self.D(z, grl_lambda) if self.use_disc else None
        return task_logits, dom_logits, z


# ----------------------------- Dataset / load -------------------------------
class IQDataset(Dataset):
    def __init__(self, X, y, dom):
        self.X = torch.as_tensor(X, dtype=torch.float32)
        self.y = torch.as_tensor(y, dtype=torch.long)
        self.dom = torch.as_tensor(dom, dtype=torch.long)

    def __len__(self):
        return self.X.shape[0]

    def __getitem__(self, i):
        return self.X[i], self.y[i], self.dom[i]


def load_rml2016a(path, max_per_class_snr=None):
    if not os.path.isfile(path):
        raise FileNotFoundError(
            f"RML2016.10a_dict.pkl not found at: {path}\n"
            f"Provide the real file via --data, or use --synthetic.")
    with open(path, "rb") as f:
        data = pickle.load(f, encoding="latin1")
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
    return (np.concatenate(Xs), np.concatenate(ys), np.concatenate(snrs), mods)


def make_synthetic(n_per_class=600, num_classes=11, length=128, seed=0):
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
    mean = Xtr.mean(axis=(0, 2), keepdims=True)
    std = Xtr.std(axis=(0, 2), keepdims=True) + 1e-8
    return (Xtr - mean) / std, (Xte - mean) / std


def split_iid(X, y, snr, test_ratio=0.2, seed=0):
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(y))
    nt = int(len(y) * test_ratio)
    te, tr = idx[:nt], idx[nt:]
    return (X[tr], y[tr], snr[tr]), (X[te], y[te], snr[te])


# ------------------------- Partitioning (selectable) ------------------------
def dirichlet_partition(labels_for_split, num_clients, alpha, seed=0, min_size=10):
    """Dir(alpha) split over a chosen categorical attribute.

    labels_for_split: integer array used as the partition attribute.
        - class label  -> LDS (label heterogeneity, paper Fig.8)
        - binned SNR id -> FDS (feature/environment heterogeneity)
    """
    rng = np.random.default_rng(seed)
    cats = np.unique(labels_for_split)
    client_idx = [[] for _ in range(num_clients)]
    for _ in range(200):
        client_idx = [[] for _ in range(num_clients)]
        for c in cats:
            idx_c = np.where(labels_for_split == c)[0]
            rng.shuffle(idx_c)
            props = rng.dirichlet(alpha * np.ones(num_clients))
            cuts = (np.cumsum(props) * len(idx_c)).astype(int)[:-1]
            for cid, s in enumerate(np.split(idx_c, cuts)):
                client_idx[cid].extend(s.tolist())
        if min(len(c) for c in client_idx) >= min_size:
            break
    return [np.array(sorted(c), dtype=np.int64) for c in client_idx]


def snr_bins(snr, n_bins=8):
    uniq = np.array(sorted(set(snr.tolist())))
    edges = np.array_split(uniq, min(n_bins, len(uniq)))
    val_to_bin = {}
    for b, grp in enumerate(edges):
        for v in grp:
            val_to_bin[int(v)] = b
    return np.array([val_to_bin[int(s)] for s in snr], dtype=np.int64)


def shard_partition_by_C(y, num_clients, classes_per_client, seed=0):
    """Pathological shard partition with controllable classes-per-client C.

    Smaller C => higher label heterogeneity (each client sees fewer classes),
    the paper's primary LDS knob. Used by the condition sweep over C.
    """
    rng = np.random.default_rng(seed)
    num_classes = int(y.max()) + 1
    C = min(classes_per_client, num_classes)
    # bucket sample indices by class
    by_class = {c: rng.permutation(np.where(y == c)[0]).tolist()
                for c in range(num_classes)}
    # assign C distinct classes to each client, guaranteeing no empty client
    client_classes = [[] for _ in range(num_clients)]
    reps = (num_clients * C) // num_classes + 1
    bag = []
    for _ in range(reps):
        order = list(range(num_classes))
        rng.shuffle(order)
        bag.extend(order)
    bi = 0
    for cid in range(num_clients):
        chosen = []
        guard = 0
        while len(chosen) < C and guard < len(bag) * 2:
            c = bag[bi % len(bag)]; bi += 1; guard += 1
            if c not in chosen:
                chosen.append(c)
        while len(chosen) < C:
            chosen.append(int(rng.integers(0, num_classes)))
        client_classes[cid] = chosen
    # how many clients share each class -> split that class's pool evenly
    class_demand = defaultdict(int)
    for cid in range(num_clients):
        for c in client_classes[cid]:
            class_demand[c] += 1
    client_idx = [[] for _ in range(num_clients)]
    class_cursor = {c: 0 for c in range(num_classes)}
    for cid in range(num_clients):
        for c in client_classes[cid]:
            pool_c = by_class[c]
            if class_demand[c] == 0 or len(pool_c) == 0:
                continue
            share = max(1, len(pool_c) // class_demand[c])
            start = class_cursor[c]
            end = min(len(pool_c), start + share)
            client_idx[cid].extend(pool_c[start:end])
            class_cursor[c] = end
    return [np.array(sorted(c), dtype=np.int64) for c in client_idx]


# --------------------- Losses / regularizers for baselines ------------------
def balanced_ce_weights(y, num_classes):
    counts = np.bincount(y, minlength=num_classes).astype(np.float64)
    counts[counts == 0] = 1.0
    w = counts.sum() / (num_classes * counts)
    return torch.tensor(w, dtype=torch.float32, device=DEVICE)


def feature_decorr_loss(z):
    z = z - z.mean(0, keepdim=True)
    std = z.std(0, keepdim=True) + 1e-8
    zc = z / std
    n = zc.shape[0]
    corr = (zc.t() @ zc) / max(1, n)
    d = corr.shape[0]
    off = corr - torch.diag(torch.diagonal(corr))
    return off.pow(2).sum() / (d * d)


# --------------------------- Aggregation ------------------------------------
def aggregate(global_model, client_states, client_sizes, skip_bn=False):
    total = float(sum(client_sizes))
    new_state = copy.deepcopy(global_model.state_dict())
    for k in new_state.keys():
        is_bn = ("bn" in k.lower()) or ("running_" in k) or ("num_batches" in k)
        if skip_bn and is_bn:
            continue
        if new_state[k].dtype.is_floating_point:
            acc = torch.zeros_like(new_state[k])
            for st, sz in zip(client_states, client_sizes):
                acc += st[k].float() * (sz / total)
            new_state[k] = acc.to(new_state[k].dtype)
        else:
            new_state[k] = client_states[int(np.argmax(client_sizes))][k]
    global_model.load_state_dict(new_state)
    return global_model


def aggregate_fedpac(global_model, states, sizes):
    """FedPAC: average all params EXCEPT the task head T.*."""
    total = float(sum(sizes))
    new_state = copy.deepcopy(global_model.state_dict())
    for k in new_state.keys():
        if k.startswith("T."):
            continue
        if new_state[k].dtype.is_floating_point:
            acc = torch.zeros_like(new_state[k])
            for st, sz in zip(states, sizes):
                acc += st[k].float() * (sz / total)
            new_state[k] = acc.to(new_state[k].dtype)
        else:
            new_state[k] = states[int(np.argmax(sizes))][k]
    global_model.load_state_dict(new_state)
    return global_model


def grl_schedule(rnd, total, gamma=10.0, lam_max=1.0):
    p = rnd / max(1, total)
    return lam_max * (2.0 / (1.0 + np.exp(-gamma * p)) - 1.0)


# ----------------------------- Local update ---------------------------------
def local_train(model, loader, method, cfg, grl_lambda, lr,
                global_params=None, class_weights=None):
    model.train()
    opt = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9)
    if method in BCE_METHODS and class_weights is not None:
        task_ce = nn.CrossEntropyLoss(weight=class_weights)
    else:
        task_ce = nn.CrossEntropyLoss()
    dom_ce = nn.CrossEntropyLoss()
    use_disc = model.use_disc and method in PSFL_METHODS
    use_prox = (method == "FedProx") and (global_params is not None)
    use_decorr = (method == "FedDecorr")
    for _ in range(cfg["local_epochs"]):
        for xb, yb, db in loader:
            xb, yb, db = xb.to(DEVICE), yb.to(DEVICE), db.to(DEVICE)
            opt.zero_grad()
            task_logits, dom_logits, z = model(xb, grl_lambda)
            loss = task_ce(task_logits, yb)
            if use_disc and dom_logits is not None:
                loss = loss + cfg["lambda_adv"] * dom_ce(dom_logits, db)
            if use_decorr:
                loss = loss + cfg["decorr_mu"] * feature_decorr_loss(z)
            if use_prox:
                prox = 0.0
                for p, g in zip(model.parameters(), global_params):
                    prox = prox + ((p - g) ** 2).sum()
                loss = loss + 0.5 * cfg["prox_mu"] * prox
            loss.backward()
            opt.step()
    return model.state_dict()


@torch.no_grad()
def evaluate_by_snr(model, X, y, snr, batch=512):
    model.eval()
    dl = DataLoader(IQDataset(X, y, np.zeros_like(y)), batch_size=batch)
    preds = []
    for xb, _, _ in dl:
        logits, _, _ = model(xb.to(DEVICE), 0.0)
        preds.append(logits.argmax(1).cpu().numpy())
    preds = np.concatenate(preds)
    overall = float((preds == y).mean())
    by_snr = {int(s): float((preds[snr == s] == y[snr == s]).mean())
              for s in sorted(set(snr.tolist()))}
    return overall, by_snr, preds


def per_class_f1(y_true, y_pred, num_classes):
    f1s = []
    for c in range(num_classes):
        tp = np.sum((y_pred == c) & (y_true == c))
        fp = np.sum((y_pred == c) & (y_true != c))
        fn = np.sum((y_pred != c) & (y_true == c))
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / (tp + fn) if (tp + fn) else 0.0
        f1s.append(2 * prec * rec / (prec + rec) if (prec + rec) else 0.0)
    return float(np.mean(f1s))


# ------------------- One full federated run for a method --------------------
def run_method(method, train_split, test_split, client_indices,
               num_classes, num_clients, cfg, seed):
    set_seed(seed)
    Xtr, ytr, snrtr = train_split
    Xte, yte, snrte = test_split
    use_disc = method in PSFL_METHODS
    skip_bn = (method == "FedBN")
    global_model = Model(num_classes, num_clients, in_ch=Xtr.shape[1],
                         length=Xtr.shape[2], use_disc=use_disc).to(DEVICE)

    loaders, sizes, weights = [], [], []
    fedpac_heads = [None] * num_clients
    for cid in range(num_clients):
        idx = client_indices[cid]
        if len(idx) == 0:
            loaders.append(None); sizes.append(0); weights.append(None); continue
        ds = IQDataset(Xtr[idx], ytr[idx], np.full(len(idx), cid, dtype=np.int64))
        loaders.append(DataLoader(ds, batch_size=min(cfg["batch_size"], len(idx)),
                                  shuffle=True))
        sizes.append(len(idx))
        weights.append(balanced_ce_weights(ytr[idx], num_classes)
                       if method in BCE_METHODS else None)

    for rnd in range(cfg["rounds"]):
        lr = cfg["lr"] if rnd < cfg["rounds"] // 3 else cfg["lr"] / 10.0
        grl_lambda = grl_schedule(rnd, cfg["rounds"], lam_max=cfg["grl_max"])
        global_params = [p.detach().clone() for p in global_model.parameters()] \
            if method == "FedProx" else None
        states, used_sizes = [], []
        for cid in range(num_clients):
            if loaders[cid] is None:
                continue
            local = copy.deepcopy(global_model)
            if method == "FedPAC" and fedpac_heads[cid] is not None:
                local.T.load_state_dict(fedpac_heads[cid])
            st = local_train(local, loaders[cid], method, cfg, grl_lambda, lr,
                             global_params=global_params,
                             class_weights=weights[cid])
            if method == "FedPAC":
                fedpac_heads[cid] = copy.deepcopy(local.T.state_dict())
            states.append(st)
            used_sizes.append(sizes[cid])
        if method == "FedPAC":
            aggregate_fedpac(global_model, states, used_sizes)
        else:
            aggregate(global_model, states, used_sizes, skip_bn=skip_bn)
        if cfg["verbose"] and (rnd % max(1, cfg["rounds"] // 5) == 0
                               or rnd == cfg["rounds"] - 1):
            ov, _, _ = evaluate_by_snr(global_model, Xte, yte, snrte)
            print(f"        [{method}] round {rnd+1}/{cfg['rounds']} acc={ov:.4f}")

    overall, by_snr, preds = evaluate_by_snr(global_model, Xte, yte, snrte)
    hi = snrte >= 0
    hi_acc = float((preds[hi] == yte[hi]).mean()) if hi.any() else float("nan")
    return {"overall_acc": overall, "high_snr_acc": hi_acc,
            "avg_f1": per_class_f1(yte, preds, num_classes), "by_snr": by_snr}


# ------------------------------ Config / data -------------------------------
def build_cfg(args):
    return {"rounds": args.rounds, "local_epochs": args.local_epochs,
            "batch_size": args.batch_size, "lr": args.lr,
            "lambda_adv": args.lambda_adv, "grl_max": args.grl_max,
            "prox_mu": args.prox_mu, "decorr_mu": args.decorr_mu,
            "verbose": args.verbose}


def load_data(args):
    if args.synthetic or (args.quick and not (args.data and os.path.isfile(args.data))):
        print("[data] Using SYNTHETIC IQ data (pipeline check only, NOT RML2016a).")
        X, y, snr, mods = make_synthetic(n_per_class=args.syn_per_class,
                                         seed=args.seeds[0])
    else:
        X, y, snr, mods = load_rml2016a(args.data, args.max_per_class_snr)
    print(f"[data] total={len(y)} classes={len(mods)} snr=[{snr.min()},{snr.max()}]")
    (Xtr, ytr, snrtr), (Xte, yte, snrte) = split_iid(X, y, snr, 0.2, args.seeds[0])
    Xtr, Xte = normalize_iq(Xtr, Xte)
    return (Xtr, ytr, snrtr), (Xte, yte, snrte), mods


def make_partition(train_split, args, alpha, seed):
    ytr, snrtr = train_split[1], train_split[2]
    attr = ytr if args.partition_by == "label" else snr_bins(snrtr, args.snr_bins)
    return dirichlet_partition(attr, args.clients, alpha, seed=seed,
                               min_size=args.min_client_size)


# ------------------------------ R3-2 driver ---------------------------------
def experiment_dirichlet(args):
    train_split, test_split, mods = load_data(args)
    num_classes = len(mods)
    cfg = build_cfg(args)
    summary_rows, curve_rows = [], []
    for alpha in args.alphas:
        for seed in args.seeds:
            parts = make_partition(train_split, args, alpha, seed)
            ss = [len(p) for p in parts]
            print(f"\n[Dir] alpha={alpha} by={args.partition_by} seed={seed} "
                  f"sizes(min/mean/max)={min(ss)}/{int(np.mean(ss))}/{max(ss)}")
            for method in args.methods:
                res = run_method(method, train_split, test_split, parts,
                                 num_classes, args.clients, cfg, seed)
                print(f"   {method:10s} overall={res['overall_acc']:.4f} "
                      f"hiSNR={res['high_snr_acc']:.4f} F1={res['avg_f1']:.4f}")
                summary_rows.append({"alpha": alpha, "method": method, "seed": seed,
                                     "overall_acc": res["overall_acc"],
                                     "high_snr_acc": res["high_snr_acc"],
                                     "avg_f1": res["avg_f1"]})
                for s, a in res["by_snr"].items():
                    curve_rows.append({"alpha": alpha, "method": method,
                                       "seed": seed, "snr": s, "acc": a})
    sp = os.path.join(args.out, f"r32_dirichlet_summary_{args.partition_by}.csv")
    cp = os.path.join(args.out, f"r32_dirichlet_curve_{args.partition_by}.csv")
    write_csv(sp, summary_rows, ["alpha", "method", "seed",
                                 "overall_acc", "high_snr_acc", "avg_f1"])
    write_csv(cp, curve_rows, ["alpha", "method", "seed", "snr", "acc"])
    print(f"\n[Dir] wrote {sp}\n[Dir] wrote {cp}")
    write_paper_table(summary_rows, args.out, args.partition_by)
    summarize(summary_rows, ("alpha", "method"),
              ("overall_acc", "high_snr_acc", "avg_f1"))
    plot_acc_vs_snr(curve_rows, args.alphas, args.methods, args.out, args.partition_by)
    plot_alpha_vs_acc(summary_rows, args.alphas, args.methods, args.out, args.partition_by)
    return summary_rows


# ------------------------- R3-3 ablation driver -----------------------------
def run_ablation_config(mode, train_split, test_split, parts,
                        num_classes, num_clients, cfg, seed):
    set_seed(seed)
    Xtr, ytr, snrtr = train_split
    Xte, yte, snrte = test_split
    use_disc = mode in ("no_grl", "psfl")
    gm = Model(num_classes, num_clients, in_ch=Xtr.shape[1],
               length=Xtr.shape[2], use_disc=use_disc).to(DEVICE)
    loaders, sizes = [], []
    for cid in range(num_clients):
        idx = parts[cid]
        if len(idx) == 0:
            loaders.append(None); sizes.append(0); continue
        ds = IQDataset(Xtr[idx], ytr[idx], np.full(len(idx), cid, np.int64))
        loaders.append(DataLoader(ds, batch_size=min(cfg["batch_size"], len(idx)),
                                  shuffle=True))
        sizes.append(len(idx))
    for rnd in range(cfg["rounds"]):
        lr = cfg["lr"] if rnd < cfg["rounds"] // 3 else cfg["lr"] / 10.0
        base_lambda = grl_schedule(rnd, cfg["rounds"], lam_max=cfg["grl_max"])
        eff_lambda = 0.0 if mode == "no_grl" else base_lambda
        states, used = [], []
        for cid in range(num_clients):
            if loaders[cid] is None:
                continue
            local = copy.deepcopy(gm)
            opt = torch.optim.SGD(local.parameters(), lr=lr, momentum=0.9)
            tce, dce = nn.CrossEntropyLoss(), nn.CrossEntropyLoss()
            use_d = local.use_disc and mode in ("no_grl", "psfl")
            local.train()
            for _ in range(cfg["local_epochs"]):
                for xb, yb, db in loaders[cid]:
                    opt.zero_grad()
                    tl, dl_, _ = local(xb, eff_lambda)
                    loss = tce(tl, yb)
                    if use_d and dl_ is not None:
                        loss = loss + cfg["lambda_adv"] * dce(dl_, db)
                    loss.backward(); opt.step()
            states.append(local.state_dict()); used.append(sizes[cid])
        aggregate(gm, states, used, skip_bn=False)
    ov, by, preds = evaluate_by_snr(gm, Xte, yte, snrte)
    hi = snrte >= 0
    return {"overall_acc": ov,
            "high_snr_acc": float((preds[hi] == yte[hi]).mean()) if hi.any() else float("nan"),
            "avg_f1": per_class_f1(yte, preds, num_classes)}


def experiment_ablation(args):
    train_split, test_split, mods = load_data(args)
    num_classes = len(mods)
    cfg = build_cfg(args)
    rows = []
    for seed in args.seeds:
        parts = make_partition(train_split, args, args.ablation_alpha, seed)
        for mode in args.configs:
            print(f"\n[Ablation] config={mode} seed={seed}")
            res = run_ablation_config(mode, train_split, test_split, parts,
                                      num_classes, args.clients, cfg, seed)
            print(f"   {mode:8s} overall={res['overall_acc']:.4f} "
                  f"hiSNR={res['high_snr_acc']:.4f} F1={res['avg_f1']:.4f}")
            rows.append({"config": mode, "seed": seed,
                         "overall_acc": res["overall_acc"],
                         "high_snr_acc": res["high_snr_acc"],
                         "avg_f1": res["avg_f1"]})
    p = os.path.join(args.out, "r33_ablation_results.csv")
    write_csv(p, rows, ["config", "seed", "overall_acc", "high_snr_acc", "avg_f1"])
    print(f"\n[Ablation] wrote {p}")
    summarize(rows, ("config",), ("overall_acc", "high_snr_acc", "avg_f1"))
    plot_ablation(rows, args.out)
    return rows


# ------------------------------- Reporting ----------------------------------
def write_csv(path, rows, fieldnames):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow(r)


def write_paper_table(summary_rows, out, partition_by):
    alphas = sorted(set(r["alpha"] for r in summary_rows))
    methods = sorted(set(r["method"] for r in summary_rows))
    agg = defaultdict(list)
    for r in summary_rows:
        agg[(r["method"], r["alpha"])].append(r["high_snr_acc"])
    path = os.path.join(out, f"r32_paper_table_{partition_by}.csv")
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["method"] + [f"alpha={a}_mean" for a in alphas]
                   + [f"alpha={a}_std" for a in alphas])
        for m in methods:
            row = [m]
            for a in alphas:
                v = agg.get((m, a), [])
                row.append(f"{np.mean(v):.4f}" if v else "")
            for a in alphas:
                v = agg.get((m, a), [])
                row.append(f"{np.std(v):.4f}" if v else "")
            w.writerow(row)
    print(f"[Dir] wrote {path}  (rows=method, cols=alpha; hi-SNR acc mean/std)")


def summarize(rows, group_keys, value_keys):
    agg = defaultdict(lambda: defaultdict(list))
    for r in rows:
        key = tuple(r[k] for k in group_keys)
        for vk in value_keys:
            agg[key][vk].append(r[vk])
    print("\n=== Summary (mean +/- std over seeds) ===")
    print(" | ".join(group_keys) + " || " + " | ".join(value_keys))
    for key in sorted(agg.keys(), key=lambda t: tuple(str(x) for x in t)):
        parts = [str(x) for x in key]
        for vk in value_keys:
            v = np.array(agg[key][vk], float)
            parts.append(f"{v.mean():.4f}+/-{v.std():.4f}")
        print(" | ".join(parts))


def _mpl():
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        return plt
    except Exception:
        return None


def plot_acc_vs_snr(curve_rows, alphas, methods, out, partition_by):
    plt = _mpl()
    if plt is None:
        return
    for alpha in alphas:
        plt.figure(figsize=(7, 4.5))
        for m in methods:
            snr_vals = sorted(set(r["snr"] for r in curve_rows
                                  if r["alpha"] == alpha and r["method"] == m))
            means = [np.mean([r["acc"] for r in curve_rows if r["alpha"] == alpha
                              and r["method"] == m and r["snr"] == s]) * 100
                     for s in snr_vals]
            plt.plot(snr_vals, means, marker="o", markersize=3, label=m)
        plt.xlabel("SNR (dB)"); plt.ylabel("Accuracy (%)")
        plt.title(f"Acc vs SNR  (Dir(alpha={alpha}), by {partition_by})")
        plt.legend(fontsize=8, ncol=2); plt.grid(True, alpha=0.3); plt.tight_layout()
        p = os.path.join(out, f"r32_acc_vs_snr_{partition_by}_alpha{alpha}.png")
        plt.savefig(p, dpi=150); plt.close()
        print(f"[plot] wrote {p}")


def plot_alpha_vs_acc(summary_rows, alphas, methods, out, partition_by):
    plt = _mpl()
    if plt is None:
        return
    plt.figure(figsize=(7, 4.5))
    for m in methods:
        means = [np.mean([r["high_snr_acc"] for r in summary_rows
                          if r["alpha"] == a and r["method"] == m]) * 100
                 for a in alphas]
        stds = [np.std([r["high_snr_acc"] for r in summary_rows
                        if r["alpha"] == a and r["method"] == m]) * 100
                for a in alphas]
        plt.errorbar([str(a) for a in alphas], means, yerr=stds,
                     marker="o", capsize=3, label=m)
    plt.xlabel("Dirichlet alpha (smaller = more heterogeneous)")
    plt.ylabel("High-SNR accuracy >=0 dB (%)")
    plt.title(f"alpha vs Acc  (by {partition_by})")
    plt.legend(fontsize=8, ncol=2); plt.grid(True, alpha=0.3); plt.tight_layout()
    p = os.path.join(out, f"r32_alpha_vs_acc_{partition_by}.png")
    plt.savefig(p, dpi=150); plt.close()
    print(f"[plot] wrote {p}")


def plot_ablation(rows, out):
    plt = _mpl()
    if plt is None:
        return
    configs = sorted(set(r["config"] for r in rows))
    means = [np.mean([r["high_snr_acc"] for r in rows if r["config"] == c]) * 100
             for c in configs]
    stds = [np.std([r["high_snr_acc"] for r in rows if r["config"] == c]) * 100
            for c in configs]
    plt.figure(figsize=(6, 4))
    plt.bar(configs, means, yerr=stds, capsize=4)
    plt.ylabel("High-SNR accuracy >=0 dB (%)")
    plt.title("R3-3: ablation of the adversarial mechanism")
    plt.grid(True, axis="y", alpha=0.3); plt.tight_layout()
    p = os.path.join(out, "r33_ablation.png")
    plt.savefig(p, dpi=150); plt.close()
    print(f"[plot] wrote {p}")


# ===========================================================================
# Condition sweep + advantage-region analysis
# ---------------------------------------------------------------------------
# Sweeps a grid of heterogeneity conditions and, for every (alpha-or-C, SNR)
# cell, computes the accuracy gap between PSFL and the best baseline at that
# cell. This makes the *conditions under which PSFL is optimal* explicit and
# data-driven, rather than asserted. Outputs:
#   - a long CSV of per-(condition, method, SNR, seed) accuracy
#   - an advantage CSV: per cell, PSFL acc, best-baseline acc, gap, winner
#   - a heatmap PNG of (PSFL - best baseline) over the (condition x SNR) grid
#   - a printed summary of the region where PSFL leads (gap > threshold)
# ===========================================================================
def _make_sweep_partition(train_split, args, het_value, seed):
    """Build a client partition for a given heterogeneity value.

    sweep_dim == 'alpha' : Dirichlet over the chosen attribute (label or snr).
    sweep_dim == 'C'     : pathological shard partition with C classes/client.
    """
    ytr, snrtr = train_split[1], train_split[2]
    if args.sweep_dim == "C":
        return shard_partition_by_C(ytr, args.clients, int(het_value), seed=seed)
    attr = ytr if args.partition_by == "label" else snr_bins(snrtr, args.snr_bins)
    return dirichlet_partition(attr, args.clients, float(het_value),
                               seed=seed, min_size=args.min_client_size)


def experiment_sweep(args):
    """Grid sweep over heterogeneity x SNR; analyze where PSFL leads."""
    train_split, test_split, mods = load_data(args)
    num_classes = len(mods)
    cfg = build_cfg(args)

    het_values = args.sweep_values if args.sweep_values is not None else (
        [3, 5, 7, 9, 11] if args.sweep_dim == "C" else args.alphas)
    primary = args.primary_method  # the method we analyze advantage FOR (PSFL)
    baselines = [m for m in args.methods if m != primary]

    long_rows = []  # het, method, seed, snr, acc
    print(f"[sweep] dim={args.sweep_dim} values={het_values} "
          f"methods={args.methods} primary={primary}")
    for het in het_values:
        for seed in args.seeds:
            parts = _make_sweep_partition(train_split, args, het, seed)
            ss = [len(p) for p in parts]
            print(f"\n[sweep] {args.sweep_dim}={het} seed={seed} "
                  f"sizes(min/mean/max)={min(ss)}/{int(np.mean(ss))}/{max(ss)}")
            for method in args.methods:
                res = run_method(method, train_split, test_split, parts,
                                 num_classes, args.clients, cfg, seed)
                print(f"   {method:10s} overall={res['overall_acc']:.4f} "
                      f"hiSNR={res['high_snr_acc']:.4f}")
                for s, a in res["by_snr"].items():
                    long_rows.append({"het": het, "method": method,
                                      "seed": seed, "snr": s, "acc": a})

    long_csv = os.path.join(args.out, f"sweep_long_{args.sweep_dim}.csv")
    write_csv(long_csv, long_rows, ["het", "method", "seed", "snr", "acc"])
    print(f"\n[sweep] wrote {long_csv}")

    # ---- advantage analysis: PSFL vs best baseline, per (het, snr) cell ----
    # average over seeds first
    acc = defaultdict(list)  # (het, method, snr) -> [acc...]
    for r in long_rows:
        acc[(r["het"], r["method"], r["snr"])].append(r["acc"])
    mean_acc = {k: float(np.mean(v)) for k, v in acc.items()}

    hets = het_values
    snrs = sorted(set(r["snr"] for r in long_rows))
    adv_rows = []
    grid = np.full((len(hets), len(snrs)), np.nan)  # gap heatmap
    for i, het in enumerate(hets):
        for j, s in enumerate(snrs):
            p_acc = mean_acc.get((het, primary, s), np.nan)
            base_vals = {b: mean_acc.get((het, b, s), np.nan) for b in baselines}
            base_vals = {b: v for b, v in base_vals.items() if not np.isnan(v)}
            if np.isnan(p_acc) or not base_vals:
                continue
            best_b = max(base_vals, key=base_vals.get)
            best_v = base_vals[best_b]
            gap = p_acc - best_v
            grid[i, j] = gap
            adv_rows.append({
                "het": het, "snr": s,
                f"{primary}_acc": round(p_acc, 4),
                "best_baseline": best_b,
                "best_baseline_acc": round(best_v, 4),
                "gap": round(gap, 4),
                "psfl_leads": int(gap > args.advantage_threshold),
            })
    adv_csv = os.path.join(args.out, f"sweep_advantage_{args.sweep_dim}.csv")
    write_csv(adv_csv, adv_rows,
              ["het", "snr", f"{primary}_acc", "best_baseline",
               "best_baseline_acc", "gap", "psfl_leads"])
    print(f"[sweep] wrote {adv_csv}")

    # ---- printed advantage-region summary ----
    leads = [r for r in adv_rows if r["psfl_leads"] == 1]
    total = len(adv_rows)
    print("\n=== Advantage region for "
          f"{primary} (gap > {args.advantage_threshold}) ===")
    print(f"{primary} leads in {len(leads)}/{total} grid cells "
          f"({100.0*len(leads)/max(1,total):.1f}%).")
    if leads:
        lead_hets = sorted(set(r["het"] for r in leads))
        lead_snrs = sorted(set(r["snr"] for r in leads))
        best_gap = max(leads, key=lambda r: r["gap"])
        print(f"  conditions where {primary} leads: "
              f"{args.sweep_dim} in {lead_hets}, SNR in "
              f"[{min(lead_snrs)},{max(lead_snrs)}] dB")
        print(f"  largest margin: gap={best_gap['gap']:.4f} at "
              f"{args.sweep_dim}={best_gap['het']}, SNR={best_gap['snr']} dB "
              f"(vs {best_gap['best_baseline']})")
    else:
        print("  (no cell exceeds the threshold at this scale — "
              "expected on tiny/synthetic runs; rerun on RML2016a at scale.)")

    plot_advantage_heatmap(grid, hets, snrs, primary, args.sweep_dim, args.out)
    return adv_rows


def plot_advantage_heatmap(grid, hets, snrs, primary, sweep_dim, out):
    plt = _mpl()
    if plt is None:
        return
    fig, ax = plt.subplots(figsize=(8, 4.5))
    vmax = np.nanmax(np.abs(grid)) if np.isfinite(np.nanmax(np.abs(grid))) else 0.1
    vmax = max(vmax, 1e-3)
    im = ax.imshow(grid, aspect="auto", origin="lower", cmap="RdBu_r",
                   vmin=-vmax, vmax=vmax)
    ax.set_xticks(range(len(snrs)))
    ax.set_xticklabels(snrs, fontsize=7, rotation=45)
    ax.set_yticks(range(len(hets)))
    ax.set_yticklabels(hets)
    ax.set_xlabel("SNR (dB)")
    ax.set_ylabel(f"heterogeneity ({sweep_dim})")
    ax.set_title(f"{primary} minus best baseline  "
                 f"(red = {primary} leads)")
    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label("accuracy gap")
    # annotate cells
    for i in range(grid.shape[0]):
        for j in range(grid.shape[1]):
            if not np.isnan(grid[i, j]):
                ax.text(j, i, f"{grid[i,j]*100:.0f}", ha="center",
                        va="center", fontsize=5,
                        color="black" if abs(grid[i, j]) < vmax * 0.6 else "white")
    plt.tight_layout()
    p = os.path.join(out, f"sweep_advantage_heatmap_{sweep_dim}.png")
    plt.savefig(p, dpi=150); plt.close()
    print(f"[plot] wrote {p}")


# --------------------------------- CLI --------------------------------------
ALL_METHODS = ["FL", "FedeAMC", "FedProx", "FedBN", "FedDecorr", "FedPAC",
               "PSFL", "PSFL-BCE"]


def parse_args():
    ap = argparse.ArgumentParser(description="PSFL CPU experiments: "
                                 "R3-2 Dirichlet (full baselines) + R3-3 ablation.")
    ap.add_argument("--experiment", choices=["dirichlet", "ablation", "sweep", "both"],
                    default="dirichlet")
    ap.add_argument("--data", default="./RML2016.10a_dict.pkl")
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--out", default="./psfl_out")
    ap.add_argument("--methods", nargs="+", default=ALL_METHODS, choices=ALL_METHODS)
    ap.add_argument("--partition_by", choices=["label", "snr"], default="label",
                    help="label => LDS (Fig.8); snr => FDS heterogeneity")
    ap.add_argument("--snr_bins", type=int, default=8)
    ap.add_argument("--clients", type=int, default=10)
    ap.add_argument("--rounds", type=int, default=30)
    ap.add_argument("--local_epochs", type=int, default=1)
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=0.01)
    ap.add_argument("--lambda_adv", type=float, default=1.0)
    ap.add_argument("--grl_max", type=float, default=1.0)
    ap.add_argument("--prox_mu", type=float, default=0.01, help="FedProx mu")
    ap.add_argument("--decorr_mu", type=float, default=0.1, help="FedDecorr weight")
    ap.add_argument("--alphas", type=float, nargs="+", default=[0.1, 0.5, 1.0])
    ap.add_argument("--min_client_size", type=int, default=10)
    ap.add_argument("--configs", nargs="+",
                    default=["fedavg", "no_disc", "no_grl", "psfl"],
                    choices=["fedavg", "no_disc", "no_grl", "psfl"])
    ap.add_argument("--ablation_alpha", type=float, default=0.1)
    # condition sweep / advantage analysis
    ap.add_argument("--sweep_dim", choices=["alpha", "C"], default="alpha",
                    help="heterogeneity axis to sweep: Dirichlet alpha, or "
                         "classes-per-client C (shard partition)")
    ap.add_argument("--sweep_values", type=float, nargs="+", default=None,
                    help="values for the swept dimension; default alphas for "
                         "alpha, [3,5,7,9,11] for C")
    ap.add_argument("--primary_method", default="PSFL", choices=ALL_METHODS,
                    help="method whose advantage region is analyzed")
    ap.add_argument("--advantage_threshold", type=float, default=0.0,
                    help="min accuracy gap over best baseline to count as a lead")
    ap.add_argument("--max_per_class_snr", type=int, default=None)
    ap.add_argument("--syn_per_class", type=int, default=600)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--verbose", action="store_true")
    return ap.parse_args()


def main():
    args = parse_args()
    os.makedirs(args.out, exist_ok=True)
    if args.quick:
        args.synthetic = True
        args.clients = 5
        args.rounds = 6
        args.seeds = [0]
        args.alphas = [0.1, 1.0]
        args.methods = ["FL", "FedProx", "FedBN", "PSFL"]
        args.configs = ["fedavg", "no_grl", "psfl"]
        args.syn_per_class = 220
        args.verbose = True
        if args.experiment == "sweep" and args.sweep_values is None:
            args.sweep_values = ([3, 7, 11] if args.sweep_dim == "C" else [0.1, 1.0])
        print("[quick] tiny synthetic smoke test.")
    # cast sweep values to int when sweeping classes-per-client
    if args.sweep_values is not None and args.sweep_dim == "C":
        args.sweep_values = [int(v) for v in args.sweep_values]
    print(f"[env] torch {torch.__version__} cpu threads={torch.get_num_threads()}")
    t0 = time.time()
    if args.experiment in ("dirichlet", "both"):
        print("\n###### R3-2: Dirichlet partitioning (full baselines) ######")
        experiment_dirichlet(args)
    if args.experiment in ("ablation", "both"):
        print("\n###### R3-3: adversarial-mechanism ablation ######")
        experiment_ablation(args)
    if args.experiment == "sweep":
        print("\n###### Condition sweep + advantage-region analysis ######")
        experiment_sweep(args)
    print(f"\n[done] wall {time.time()-t0:.1f}s  outputs in {args.out}/")


if __name__ == "__main__":
    main()
