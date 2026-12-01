import torch.nn as nn

from modules import attention, embeddings


class FeedForward(nn.Module):
    def __init__(self, embedding_size, dropout):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(in_features=embedding_size, out_features=4 * embedding_size),
            nn.ReLU(),
            nn.Linear(in_features=4 * embedding_size, out_features=embedding_size),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return self.layers(x)


class Block(nn.Module):
    def __init__(
        self, causal, embedding_size, head_count, sequence_len, dropout, cross=False
    ):
        super().__init__()
        if cross and not causal:
            raise ValueError("Cross-attention requires causal self-attention")

        self.cross = cross

        self.layer_norm1 = nn.LayerNorm(embedding_size)
        self.self_attention = attention.MultiHeadAttention(
            causal=causal,
            embedding_size=embedding_size,
            head_count=head_count,
            sequence_len=sequence_len,
            dropout=dropout,
        )

        if cross:
            self.layer_norm3 = nn.LayerNorm(embedding_size)
            self.cross_attention = attention.MultiHeadAttention(
                causal=False,
                embedding_size=embedding_size,
                head_count=head_count,
                sequence_len=sequence_len,
                dropout=dropout,
            )

        self.layer_norm2 = nn.LayerNorm(embedding_size)
        self.feed_forward = FeedForward(embedding_size=embedding_size, dropout=dropout)

    def forward(self, x, memory=None):
        x = x + self.self_attention(self.layer_norm1(x))
        if self.cross:
            x = x + self.cross_attention(self.layer_norm3(x), memory)
        x = x + self.feed_forward(self.layer_norm2(x))
        return x


class Transformer(nn.Module):
    def __init__(
        self,
        causal,
        vocab_size,
        embedding_size,
        sequence_len,
        head_count,
        layer_count,
        dropout,
    ):
        super().__init__()
        self.layers = nn.Sequential(
            embeddings.TokenAndPositionEmbedding(
                vocab_size=vocab_size,
                embedding_size=embedding_size,
                sequence_len=sequence_len,
            ),
            nn.Sequential(
                *[
                    Block(
                        causal=causal,
                        embedding_size=embedding_size,
                        head_count=head_count,
                        sequence_len=sequence_len,
                        dropout=dropout,
                    )
                    for _ in range(layer_count)
                ]
            ),
            nn.LayerNorm(embedding_size),
            nn.Linear(in_features=embedding_size, out_features=vocab_size),
        )

    def forward(self, x):
        return self.layers(x)
