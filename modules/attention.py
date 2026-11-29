import torch
import torch.nn as nn


class SelfAttention(nn.Module):
    def __init__(self, causal, embedding_size, head_size, sequence_len, dropout):
        super().__init__()

        self.head_size = head_size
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
            torch.ones(size=(sequence_len, sequence_len), dtype=torch.bool)
        )
        self.register_buffer(name="mask", tensor=tril, persistent=False)

    def forward(self, x):
        query = self.query(x)
        key = self.key(x)
        value = self.value(x)

        T = x.size(1)

        scores = query @ key.transpose(dim0=-2, dim1=-1) * self.head_size**-0.5
        if self.causal:
            scores = scores.masked_fill(mask=~self.mask[:T, :T], value=float("-inf"))
        weights = torch.softmax(input=scores, dim=-1)

        return self.dropout(weights) @ value


class MultiHeadAttention(nn.Module):
    def __init__(self, causal, embedding_size, head_count, sequence_len, dropout):
        super().__init__()
        self.heads = nn.ModuleList(
            [
                SelfAttention(
                    causal=causal,
                    embedding_size=embedding_size,
                    head_size=embedding_size // head_count,
                    sequence_len=sequence_len,
                    dropout=dropout,
                )
                for _ in range(head_count)
            ]
        )
        self.projection = nn.Linear(
            in_features=embedding_size, out_features=embedding_size
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        head_outputs = []
        for head in self.heads:
            head_output = head(x)
            head_outputs.append(head_output)
        proj = self.projection(torch.cat(head_outputs, dim=-1))
        return self.dropout(proj)
