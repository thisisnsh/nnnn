import torch
import torch.nn as nn


class TokenAndPositionEmbedding(nn.Module):
    def __init__(self, vocab_size, embedding_size, sequence_len):
        super().__init__()

        self.token_embedding = nn.Embedding(num_embeddings=vocab_size, embedding_dim=embedding_size)
        self.position_embedding = nn.Embedding(num_embeddings=sequence_len, embedding_dim=embedding_size)

    def forward(self, x):
        return self.token_embedding(x) + self.position_embedding(torch.arange(x.size(1)))


class SelfAttention(nn.Module):
    def __init__(self, embedding_size, head_size, sequence_len):
        super().__init__()

        self.head_size = head_size
        self.query = nn.Linear(in_features=embedding_size, out_features=head_size, bias=False)
        self.key = nn.Linear(in_features=embedding_size, out_features=head_size, bias=False)
        self.value = nn.Linear(in_features=embedding_size, out_features=head_size, bias=False)

        tril = torch.tril(torch.ones(size=(sequence_len, sequence_len), dtype=torch.bool))
        self.register_buffer(name="mask", tensor=tril, persistent=False)

    def forward(self, x):
        query = self.query(x)
        key = self.key(x)
        value = self.value(x)

        T = x.size(1)

        scores = query @ key.transpose(dim0=-2, dim1=-1) * self.head_size ** -0.5
        scores = scores.masked_fill(mask=~self.mask[:T, :T], value=float("-inf"))
        weights = torch.softmax(input=scores, dim=-1)

        return weights @ value
