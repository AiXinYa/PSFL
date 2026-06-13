"""Shared helpers for experiment drivers: data prep and partition building."""

import os

from ..data import (load_rml2016a, make_synthetic, normalize_iq, split_iid,
                    dirichlet_partition, shard_partition_by_C, snr_bins)


def load_and_split(args):
    """Load data (real or synthetic), do an IID train/test split, normalize."""
    use_synth = args.synthetic or (
        args.quick and not (args.data and os.path.isfile(args.data)))
    if use_synth:
        print("[data] SYNTHETIC IQ data (pipeline check only, NOT RML2016a).")
        X, y, snr, mods = make_synthetic(n_per_class=args.syn_per_class,
                                         seed=args.seeds[0])
    else:
        X, y, snr, mods = load_rml2016a(args.data, args.max_per_class_snr)
    print(f"[data] total={len(y)} classes={len(mods)} snr=[{snr.min()},{snr.max()}]")
    (Xtr, ytr, snrtr), (Xte, yte, snrte) = split_iid(X, y, snr, 0.2, args.seeds[0])
    Xtr, Xte = normalize_iq(Xtr, Xte)
    return (Xtr, ytr, snrtr), (Xte, yte, snrte), mods


def build_partition(train_split, args, alpha, seed):
    """Dirichlet partition by label or binned SNR."""
    ytr, snrtr = train_split[1], train_split[2]
    attr = ytr if args.partition_by == "label" else snr_bins(snrtr, args.snr_bins)
    return dirichlet_partition(attr, args.clients, alpha, seed=seed,
                               min_size=args.min_client_size)


def build_sweep_partition(train_split, args, het_value, seed):
    """Partition for the sweep: shard-by-C or Dirichlet alpha."""
    ytr, snrtr = train_split[1], train_split[2]
    if args.sweep_dim == "C":
        return shard_partition_by_C(ytr, args.clients, int(het_value), seed=seed)
    attr = ytr if args.partition_by == "label" else snr_bins(snrtr, args.snr_bins)
    return dirichlet_partition(attr, args.clients, float(het_value),
                               seed=seed, min_size=args.min_client_size)
