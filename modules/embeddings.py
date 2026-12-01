import torch
import torch.nn as nn

# B: batch size, T: sequence length, E: embedding size, V: vocab size


class TokenAndPositionEmbedding(nn.Module):
    def __init__(self, max_sequence_length, embedding_size, vocab_size):
        super().__init__()

        self.token_embedding = nn.Embedding(
            num_embeddings=vocab_size, embedding_dim=embedding_size
        )
        self.position_embedding = nn.Embedding(
            num_embeddings=max_sequence_length, embedding_dim=embedding_size
        )

    def forward(self, x):
        # x: (B, T) token ids
        positions = torch.arange(x.size(1), device=x.device)  # (T,)
        # (B, T, E) + (T, E) broadcasts to (B, T, E)
        return self.token_embedding(x) + self.position_embedding(positions)
