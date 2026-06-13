"""Client partitioning strategies: Dirichlet, SNR binning, shard-by-C."""

from collections import defaultdict

import numpy as np


def dirichlet_partition(labels_for_split, num_clients, alpha, seed=0, min_size=10):
    """Dir(alpha) split over a chosen categorical attribute.

    labels_for_split: integer array used as the partition attribute.
        - class label   -> LDS (label heterogeneity, paper Fig. 8)
        - binned SNR id  -> FDS (feature/environment heterogeneity)
    Smaller alpha => more skewed. Retries until every client has >= min_size.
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
    """Map raw SNR values to n_bins ordinal bins for FDS partitioning."""
    uniq = np.array(sorted(set(snr.tolist())))
    edges = np.array_split(uniq, min(n_bins, len(uniq)))
    val_to_bin = {}
    for b, grp in enumerate(edges):
        for v in grp:
            val_to_bin[int(v)] = b
    return np.array([val_to_bin[int(s)] for s in snr], dtype=np.int64)


def shard_partition_by_C(y, num_clients, classes_per_client, seed=0):
    """Pathological shard partition with controllable classes-per-client C.

    Smaller C => higher label heterogeneity. Guarantees every client receives
    exactly C distinct classes (no empty clients).
    """
    rng = np.random.default_rng(seed)
    num_classes = int(y.max()) + 1
    C = min(classes_per_client, num_classes)
    by_class = {c: rng.permutation(np.where(y == c)[0]).tolist()
                for c in range(num_classes)}

    # assign C distinct classes to each client via a shuffled balanced bag
    reps = (num_clients * C) // num_classes + 1
    bag = []
    for _ in range(reps):
        order = list(range(num_classes))
        rng.shuffle(order)
        bag.extend(order)
    bi = 0
    client_classes = [[] for _ in range(num_clients)]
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

    # split each class's pool evenly among the clients that requested it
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
