"""Federated training orchestration: full runs for a method / ablation config."""

import copy

import numpy as np
from torch.utils.data import DataLoader

from ..config import PSFL_METHODS, BCE_METHODS, set_seed
from ..data import IQDataset
from ..device import get_device
from ..evaluation import evaluate_by_snr, per_class_f1, high_snr_accuracy
from ..losses import balanced_ce_weights
from ..models import PSFLModel
from .aggregation import aggregate, aggregate_fedpac, grl_schedule
from .local_train import local_train, local_train_ablation


def _build_loaders(Xtr, ytr, client_indices, num_clients, num_classes,
                   method, cfg):
    loaders, sizes, weights = [], [], []
    for cid in range(num_clients):
        idx = client_indices[cid]
        if len(idx) == 0:
            loaders.append(None); sizes.append(0); weights.append(None)
            continue
        ds = IQDataset(Xtr[idx], ytr[idx], np.full(len(idx), cid, dtype=np.int64))
        loaders.append(DataLoader(
            ds, batch_size=min(cfg.batch_size, len(idx)), shuffle=True,
            num_workers=cfg.num_workers, pin_memory=cfg.pin_memory))
        sizes.append(len(idx))
        weights.append(balanced_ce_weights(ytr[idx], num_classes)
                       if method in BCE_METHODS else None)
    return loaders, sizes, weights


def run_method(method, train_split, test_split, client_indices,
               num_classes, num_clients, cfg, seed):
    """Train one full federated model for a named method; return metrics."""
    set_seed(seed)
    device = get_device()
    Xtr, ytr, snrtr = train_split
    Xte, yte, snrte = test_split

    use_disc = method in PSFL_METHODS
    skip_bn = (method == "FedBN")
    global_model = PSFLModel(num_classes, num_clients, in_ch=Xtr.shape[1],
                             length=Xtr.shape[2], use_disc=use_disc).to(device)

    loaders, sizes, weights = _build_loaders(
        Xtr, ytr, client_indices, num_clients, num_classes, method, cfg)
    fedpac_heads = [None] * num_clients

    for rnd in range(cfg.rounds):
        lr = cfg.lr if rnd < cfg.rounds // 3 else cfg.lr / 10.0
        grl_lambda = grl_schedule(rnd, cfg.rounds, lam_max=cfg.grl_max)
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

        if cfg.verbose and (rnd % max(1, cfg.rounds // 5) == 0
                            or rnd == cfg.rounds - 1):
            ov, _, _ = evaluate_by_snr(global_model, Xte, yte, snrte)
            print(f"        [{method}] round {rnd+1}/{cfg.rounds} acc={ov:.4f}")

    overall, by_snr, preds = evaluate_by_snr(global_model, Xte, yte, snrte)
    return {"overall_acc": overall,
            "high_snr_acc": high_snr_accuracy(preds, yte, snrte),
            "avg_f1": per_class_f1(yte, preds, num_classes),
            "by_snr": by_snr}


def run_ablation_config(mode, train_split, test_split, client_indices,
                        num_classes, num_clients, cfg, seed):
    """Train one ablation config: fedavg | no_disc | no_grl | psfl."""
    set_seed(seed)
    device = get_device()
    Xtr, ytr, snrtr = train_split
    Xte, yte, snrte = test_split

    use_disc = mode in ("no_grl", "psfl")
    gm = PSFLModel(num_classes, num_clients, in_ch=Xtr.shape[1],
                   length=Xtr.shape[2], use_disc=use_disc).to(device)

    loaders, sizes, _ = _build_loaders(
        Xtr, ytr, client_indices, num_clients, num_classes, "FL", cfg)

    for rnd in range(cfg.rounds):
        lr = cfg.lr if rnd < cfg.rounds // 3 else cfg.lr / 10.0
        base_lambda = grl_schedule(rnd, cfg.rounds, lam_max=cfg.grl_max)
        eff_lambda = 0.0 if mode == "no_grl" else base_lambda
        states, used = [], []
        for cid in range(num_clients):
            if loaders[cid] is None:
                continue
            local = copy.deepcopy(gm)
            st = local_train_ablation(local, loaders[cid], mode, cfg,
                                      eff_lambda, lr)
            states.append(st); used.append(sizes[cid])
        aggregate(gm, states, used, skip_bn=False)

    overall, by_snr, preds = evaluate_by_snr(gm, Xte, yte, snrte)
    return {"overall_acc": overall,
            "high_snr_acc": high_snr_accuracy(preds, yte, snrte),
            "avg_f1": per_class_f1(yte, preds, num_classes),
            "by_snr": by_snr}
