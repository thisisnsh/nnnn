import torch
import torch.nn as nn


class TokenAndPositionEmbedding(nn.Module):
    def __init__(self, vocab_size, embedding_size, sequence_len):
        super().__init__()

        self.token_embedding = nn.Embedding(
            num_embeddings=vocab_size, embedding_dim=embedding_size
        )
        self.position_embedding = nn.Embedding(
            num_embeddings=sequence_len, embedding_dim=embedding_size
        )

    def forward(self, x):
        return self.token_embedding(x) + self.position_embedding(
            torch.arange(x.size(1), device=x.device)
        )
