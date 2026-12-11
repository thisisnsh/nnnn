import torch.nn as nn


class SwiGLU(nn.Module):
    def __init__(self, embedding_size, feed_forward_size):
        super().__init__()
        # (B, T, E) -> (B, T, F)
        self.gate = nn.Linear(embedding_size, feed_forward_size, bias=False)
        # (B, T, E) -> (B, T, F)
        self.up = nn.Linear(embedding_size, feed_forward_size, bias=False)
        # (B, T, F) -> (B, T, E)
        self.down = nn.Linear(feed_forward_size, embedding_size, bias=False)

    def forward(self, x):
        # (B, T, E) -> (B, T, F)
        gate = nn.functional.silu(self.gate(x))
        # (B, T, F) * (B, T, F) -> (B, T, F)
        hidden = gate * self.up(x)
        # (B, T, F) -> (B, T, E)
        return self.down(hidden)
