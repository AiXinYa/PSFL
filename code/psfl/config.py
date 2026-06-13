"""Experiment configuration object and reproducibility helpers."""

from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np
import torch


def set_seed(seed: int):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


@dataclass
class TrainConfig:
    """Hyperparameters shared by all federated training routines."""
    rounds: int = 30
    local_epochs: int = 1
    batch_size: int = 64
    lr: float = 0.01
    lambda_adv: float = 1.0       # weight on the distribution (adversarial) loss
    grl_max: float = 1.0          # max GRL coefficient for the DANN ramp
    prox_mu: float = 0.01         # FedProx proximal weight
    decorr_mu: float = 0.1        # FedDecorr regularizer weight
    num_workers: int = 0          # DataLoader workers (0 = main process)
    pin_memory: bool = False      # set True on GPU for faster host->device copy
    verbose: bool = False


# Method / config registries used across the package.
ALL_METHODS = ["FL", "FedeAMC", "FedProx", "FedBN", "FedDecorr", "FedPAC",
               "PSFL", "PSFL-BCE"]
PSFL_METHODS = {"PSFL", "PSFL-BCE"}      # use the adversarial distribution net
BCE_METHODS = {"FedeAMC", "PSFL-BCE"}    # use balanced CE for the task loss
ABLATION_CONFIGS = ["fedavg", "no_disc", "no_grl", "psfl"]
