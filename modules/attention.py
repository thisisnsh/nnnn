import torch
import torch.nn as nn


class Attention(nn.Module):
    def __init__(self, max_sequence_length, embedding_size, head_size, dropout, causal):
        super().__init__()

        self.head_size = head_size

        # See only previous positions when true, otherwise see all positions
        self.causal = causal

        self.query = nn.Linear(
            in_features=embedding_size, out_features=head_size, bias=False
        )
        self.key = nn.Linear(
            in_features=embedding_size, out_features=head_size, bias=False
        )
        self.value = nn.Linear(
            in_features=embedding_size, out_features=head_size, bias=False
        )
        self.dropout = nn.Dropout(dropout)

        tril = torch.tril(
            torch.ones(
                size=(max_sequence_length, max_sequence_length), dtype=torch.bool
            )
        )
        self.register_buffer("mask", tensor=tril, persistent=False)

    def forward(self, x, memory=None, padding_mask=None):
        # Self-attention, x attends to itself, when memory is not given
        # Cross-attention, queries from x, keys/values from memory (encoder output), when memory is given
        # Padding mask is True where the key position is [PAD]

        # x: (B, T, E), memory: (B, S, E), S = T for self-attention
        if memory is None:
            memory = x

        # (B, T, K)
        query = self.query(x)

        # (B, S, K)
        key = self.key(memory)

        # (B, S, K)
        value = self.value(memory)

        T = x.size(1)

        # (B, T, K) @ (B, K, S) -> (B, T, S)
        scores = query @ key.transpose(dim0=-2, dim1=-1) * self.head_size**-0.5
        if self.causal:
            scores = scores.masked_fill(~self.mask[:T, :T], value=float("-inf"))

        # padding_mask: (B, S)
        if padding_mask is not None:
            # (B, 1, S)
            padding_mask = padding_mask.reshape(padding_mask.size(0), 1, -1)
            scores = scores.masked_fill(padding_mask, value=float("-inf"))

        # (B, T, S)
        weights = torch.softmax(scores, dim=-1)

        # (B, T, S) @ (B, S, K) -> (B, T, K)
        return self.dropout(weights) @ value


class MultiHeadAttention(nn.Module):
    def __init__(
        self, max_sequence_length, embedding_size, head_count, dropout, causal
    ):
        super().__init__()
        self.heads = nn.ModuleList(
            [
                Attention(
                    max_sequence_length=max_sequence_length,
                    embedding_size=embedding_size,
                    head_size=embedding_size // head_count,
                    dropout=dropout,
                    causal=causal,
                )
                for _ in range(head_count)
            ]
        )
        self.output_projection = nn.Linear(
            in_features=embedding_size, out_features=embedding_size
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, memory=None, padding_mask=None):
        # x: (B, T, E), memory: (B, S, E)
        head_outputs = []
        for head in self.heads:
            # (B, T, K)
            head_output = head(x, memory, padding_mask)
            head_outputs.append(head_output)

        # head_count * (B, T, K) -> (B, T, E), since K = E // head_count
        concatenated = torch.cat(head_outputs, dim=-1)

        # (B, T, E)
        return self.dropout(self.output_projection(concatenated))
