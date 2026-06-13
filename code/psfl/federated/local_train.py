"""Client-side local update, dispatching on the method/config."""

import torch
import torch.nn as nn

from ..config import PSFL_METHODS, BCE_METHODS
from ..device import get_device
from ..losses import feature_decorr_loss


def local_train(model, loader, method, cfg, grl_lambda, lr,
                global_params=None, class_weights=None):
    """One client's local update for a named baseline/PSFL method.

    Method-specific behavior:
      FedeAMC / PSFL-BCE : balanced CE task loss (via class_weights)
      FedProx            : + proximal term to the global params
      FedDecorr          : + feature-decorrelation regularizer
      PSFL / PSFL-BCE    : + adversarial distribution loss through the GRL
    """
    device = get_device()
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

    for _ in range(cfg.local_epochs):
        for xb, yb, db in loader:
            xb, yb, db = xb.to(device), yb.to(device), db.to(device)
            opt.zero_grad()
            task_logits, dom_logits, z = model(xb, grl_lambda)
            loss = task_ce(task_logits, yb)
            if use_disc and dom_logits is not None:
                loss = loss + cfg.lambda_adv * dom_ce(dom_logits, db)
            if use_decorr:
                loss = loss + cfg.decorr_mu * feature_decorr_loss(z)
            if use_prox:
                prox = 0.0
                for p, g in zip(model.parameters(), global_params):
                    prox = prox + ((p - g) ** 2).sum()
                loss = loss + 0.5 * cfg.prox_mu * prox
            loss.backward()
            opt.step()
    return model.state_dict()


def local_train_ablation(model, loader, mode, cfg, eff_lambda, lr):
    """Local update for the ablation configs (fedavg/no_disc/no_grl/psfl).

    eff_lambda is the GRL coefficient already resolved by the caller
    (0.0 for the no_grl config).
    """
    device = get_device()
    model.train()
    opt = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9)
    task_ce, dom_ce = nn.CrossEntropyLoss(), nn.CrossEntropyLoss()
    use_disc = model.use_disc and mode in ("no_grl", "psfl")
    for _ in range(cfg.local_epochs):
        for xb, yb, db in loader:
            xb, yb, db = xb.to(device), yb.to(device), db.to(device)
            opt.zero_grad()
            task_logits, dom_logits, _ = model(xb, eff_lambda)
            loss = task_ce(task_logits, yb)
            if use_disc and dom_logits is not None:
                loss = loss + cfg.lambda_adv * dom_ce(dom_logits, db)
            loss.backward()
            opt.step()
    return model.state_dict()
