"""The three sub-networks of PSFL: feature extractor F, task net T, dist net D.

Architecture follows the manuscript (AMC task):
  F : 3x Conv1d(64) kernels 3/5/5 strides 2/1/1, each + ReLU + BN1d,
      then AvgPool1d(kernel=5, stride=5), flatten.
  T : FC(128)+ReLU -> FC(128)+ReLU -> FC(num_classes)   (CE applies softmax)
  D : GRL -> FC(128)+ReLU -> FC(num_domains)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from .grl import grad_reverse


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
        """Infer the flattened feature dimension for a given input length."""
        was = self.training
        self.eval()
        dummy = torch.zeros(1, in_ch, length,
                            device=next(self.parameters()).device)
        d = self.forward(dummy).shape[1]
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
