"""Federated aggregation strategies."""

import copy

import numpy as np
import torch


def aggregate(global_model, client_states, client_sizes, skip_bn=False):
    """Weighted FedAvg. If skip_bn, BatchNorm params/buffers stay (FedBN)."""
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


def aggregate_fedpac(global_model, client_states, client_sizes):
    """FedPAC: average everything EXCEPT the task head T.* (kept per-client)."""
    total = float(sum(client_sizes))
    new_state = copy.deepcopy(global_model.state_dict())
    for k in new_state.keys():
        if k.startswith("T."):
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


def grl_schedule(round_idx, total_rounds, gamma=10.0, lam_max=1.0):
    """DANN-style ramp of the GRL coefficient from 0 -> lam_max."""
    p = round_idx / max(1, total_rounds)
    return lam_max * (2.0 / (1.0 + np.exp(-gamma * p)) - 1.0)
