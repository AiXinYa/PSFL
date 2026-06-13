"""Combined PSFL model bundling F, T and an optional distribution net D."""

import torch.nn as nn

from .networks import FeatureExtractor, TaskNetwork, DistributionNetwork


class PSFLModel(nn.Module):
    """Feature extractor + task head, plus an optional GRL discriminator.

    use_disc=False yields a plain FedAvg backbone (no distribution network),
    used by FL / FedProx / FedBN / FedDecorr / FedPAC and the fedavg/no_disc
    ablation configs.
    """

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
