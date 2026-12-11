import torch
import torch.nn as nn


class RMSNorm(nn.Module):
    def __init__(self, embedding_size, eps):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(embedding_size))

    def forward(self, x):
        # (B, T, E) -> (B, T, E)
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight
