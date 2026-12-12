import torch
import torch.nn as nn


class TokenAndPositionEmbedding(nn.Module):
    def __init__(self, max_sequence_length, embedding_size, vocab_size):
        super().__init__()

        self.token_embedding = nn.Embedding(
            num_embeddings=vocab_size, embedding_dim=embedding_size
        )
        self.position_embedding = nn.Embedding(
            num_embeddings=max_sequence_length, embedding_dim=embedding_size
        )

    # x: (B, T)
    def forward(self, x):
        # (T,)
        positions = torch.arange(x.size(1), device=x.device)

        # (B, T, E) + (T, E) -> (B, T, E)
        return self.token_embedding(x) + self.position_embedding(positions)


def rope_angles(max_sequence_length, head_size, base):
    inverse_frequencies = base ** (-torch.arange(0, head_size, 2) / head_size)
    positions = torch.arange(max_sequence_length).float()
    # (T, 1) * (1, K/2) -> (T, K/2)
    angles = positions.unsqueeze(1) * inverse_frequencies.unsqueeze(0)
    # (T, K/2)
    return angles.cos(), angles.sin()


# x: (B, heads, T, K), cos: (T, K/2), sin: (T, K/2)
def apply_rope(x, cos, sin):
    # (B, heads, T, K) -> (B, heads, T, K/2) each
    even, odd = x[..., 0::2], x[..., 1::2]
    # (B, heads, T, K/2) * (T, K/2) -> (B, heads, T, K/2)
    rotated_even = even * cos - odd * sin
    rotated_odd = even * sin + odd * cos
    # (B, heads, T, K/2, 2) -> (B, heads, T, K)
    return torch.stack([rotated_even, rotated_odd], dim=-1).flatten(start_dim=-2)
