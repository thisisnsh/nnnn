import torch
import torch.nn as nn

from modules import embeddings


class Attention(nn.Module):
    def __init__(self, max_sequence_length, embedding_size, head_size, dropout, causal):
        super().__init__()

        self.head_size = head_size

        # see only previous positions when true, otherwise see all positions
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

    # x: (B, T, E), memory: (B, S, E), padding_mask: (B, S)
    def forward(self, x, memory=None, padding_mask=None):
        # self-attention, x attends to itself, when memory is not given
        # cross-attention, queries from x, keys/values from memory (encoder output), when memory is given
        # padding mask is True where the key position is [PAD]

        # S = T for self-attention
        if memory is None:
            memory = x

        # (B, T, E) -> (B, T, K)
        query = self.query(x)
        # (B, S, E) -> (B, S, K)
        key = self.key(memory)
        # (B, S, E) -> (B, S, K)
        value = self.value(memory)

        T = x.size(1)

        # (B, T, K) @ (B, K, S) -> (B, T, S)
        scores = query @ key.transpose(dim0=-2, dim1=-1) * self.head_size**-0.5
        if self.causal:
            scores = scores.masked_fill(~self.mask[:T, :T], value=float("-inf"))

        if padding_mask is not None:
            # (B, S) -> (B, 1, S)
            padding_mask = padding_mask.reshape(padding_mask.size(0), 1, -1)
            scores = scores.masked_fill(padding_mask, value=float("-inf"))

        # (B, T, S) -> (B, T, S)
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

    # x: (B, T, E), memory: (B, S, E), padding_mask: (B, S)
    def forward(self, x, memory=None, padding_mask=None):
        head_outputs = []
        for head in self.heads:
            # (B, T, E), (B, S, E) -> (B, T, K)
            head_output = head(x, memory, padding_mask)
            head_outputs.append(head_output)

        # K = E // head_count
        # head_count x (B, T, K) -> (B, T, E)
        concatenated = torch.cat(head_outputs, dim=-1)

        # (B, T, E) -> (B, T, E)
        return self.dropout(self.output_projection(concatenated))


class GroupedQueryAttention(nn.Module):
    def __init__(self, embedding_size, head_count, kv_head_count):
        super().__init__()
        self.head_count = head_count  # H
        self.kv_head_count = kv_head_count  # G
        self.head_size = embedding_size // head_count  # K

        # (B, T, E) -> (B, T, H * K)
        self.query = nn.Linear(embedding_size, head_count * self.head_size, bias=False)
        # (B, T, E) -> (B, T, G * K)
        self.key = nn.Linear(embedding_size, kv_head_count * self.head_size, bias=False)
        # (B, T, E) -> (B, T, G * K)
        self.value = nn.Linear(
            embedding_size, kv_head_count * self.head_size, bias=False
        )
        # (B, T, H * K) -> (B, T, E)
        self.output_projection = nn.Linear(
            head_count * self.head_size, embedding_size, bias=False
        )

    # x: (B, T, E)
    def forward(self, x, cos, sin, start_position, cache=None):
        batch_size, sequence_length, _ = x.shape

        # (B, T, E) -> (B, T, H * K) -> (B, T, H, K) -> (B, H, T, K)
        query = (
            self.query(x)
            .view(batch_size, sequence_length, self.head_count, self.head_size)
            .transpose(1, 2)
        )
        # (B, T, E) -> (B, T, G * K) -> (B, T, G, K) -> (B, G, T, K)
        key = (
            self.key(x)
            .view(batch_size, sequence_length, self.kv_head_count, self.head_size)
            .transpose(1, 2)
        )
        value = (
            self.value(x)
            .view(batch_size, sequence_length, self.kv_head_count, self.head_size)
            .transpose(1, 2)
        )

        # rotate query and key
        cos = cos[start_position : start_position + sequence_length, :]
        sin = sin[start_position : start_position + sequence_length, :]

        # (B, H, T, K) -> (B, H, T, K)
        query = embeddings.apply_rope(query, cos=cos, sin=sin)
        # (B, G, T, K) -> (B, G, T, K)
        key = embeddings.apply_rope(key, cos=cos, sin=sin)

        if cache is not None:
            if "key" in cache:
                # past + new along time
                # (B, G, S_past, K), (B, G, T, K) -> (B, G, S, K)
                key = torch.cat([cache["key"], key], dim=2)
                value = torch.cat([cache["value"], value], dim=2)
            cache["key"] = key
            cache["value"] = value

        total_length = key.size(2)  # S

        # H // G = 2
        group_size = self.head_count // self.kv_head_count
        # (B, G, S, K) -> (B, H, S, K)
        key = key.repeat_interleave(group_size, dim=1)
        value = value.repeat_interleave(group_size, dim=1)

        # (B, H, T, K) @ (B, H, K, S) -> (B, H, T, S)
        scores = query @ key.transpose(-2, -1) * self.head_size**-0.5

        # (T, S)
        mask = torch.ones(
            sequence_length, total_length, dtype=torch.bool, device=x.device
        ).tril(diagonal=total_length - sequence_length)
        # mask broadcasts over B and H
        # (B, H, T, S) -> (B, H, T, S)
        scores = scores.masked_fill(~mask, float("-inf"))

        # (B, H, T, S) -> (B, H, T, S)
        weights = torch.softmax(scores, dim=-1)
        # (B, H, T, S) @ (B, H, S, K) -> (B, H, T, K)
        output = weights @ value

        # (B, H, T, K) -> (B, T, H, K) -> (B, T, H * K)
        output = output.transpose(1, 2).reshape(
            batch_size, sequence_length, self.head_count * self.head_size
        )
        # (B, T, H * K) -> (B, T, E)
        return self.output_projection(output)
