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
        # (B, T, E) -> (B, T, 4E) -> (B, T, E)
        return self.layers(x)


class Block(nn.Module):
    def __init__(
        self,
        max_sequence_length,
        embedding_size,
        head_count,
        dropout,
        causal_self_attention,
        cross_attention=False,
    ):
        super().__init__()
        if cross_attention and not causal_self_attention:
            raise ValueError("Cross-attention requires causal_self_attention")

        self.self_attention_norm = nn.LayerNorm(embedding_size)
        self.self_attention = attention.MultiHeadAttention(
            max_sequence_length=max_sequence_length,
            embedding_size=embedding_size,
            head_count=head_count,
            dropout=dropout,
            causal=causal_self_attention,
        )

        self.cross_attention = None
        if cross_attention:
            self.cross_attention_norm = nn.LayerNorm(embedding_size)
            self.cross_attention = attention.MultiHeadAttention(
                max_sequence_length=max_sequence_length,
                embedding_size=embedding_size,
                head_count=head_count,
                dropout=dropout,
                causal=False,
            )

        self.feed_forward_norm = nn.LayerNorm(embedding_size)
        self.feed_forward = FeedForward(embedding_size=embedding_size, dropout=dropout)

    # x: (B, T, E), memory: (B, S, E)
    def forward(self, x, memory=None):
        # memory is the encoder output, only used by cross-attention

        # (B, T, E) -> (B, T, E)
        x = x + self.self_attention(self.self_attention_norm(x))
        if self.cross_attention is not None:
            # (B, T, E), (B, S, E) -> (B, T, E)
            x = x + self.cross_attention(self.cross_attention_norm(x), memory)

        # (B, T, E) -> (B, T, E)
        x = x + self.feed_forward(self.feed_forward_norm(x))
        return x


class Transformer(nn.Module):
    def __init__(
        self,
        max_sequence_length,
        embedding_size,
        vocab_size,
        head_count,
        block_count,
        dropout,
        causal_self_attention,
    ):
        super().__init__()
        self.layers = nn.Sequential(
            embeddings.TokenAndPositionEmbedding(
                max_sequence_length=max_sequence_length,
                embedding_size=embedding_size,
                vocab_size=vocab_size,
            ),
            nn.Sequential(
                *[
                    Block(
                        max_sequence_length=max_sequence_length,
                        embedding_size=embedding_size,
                        head_count=head_count,
                        dropout=dropout,
                        causal_self_attention=causal_self_attention,
                    )
                    for _ in range(block_count)
                ]
            ),
            nn.LayerNorm(embedding_size),
            nn.Linear(in_features=embedding_size, out_features=vocab_size),
        )

    def forward(self, x):
        # (B, T) -> (B, T, E) -> (B, T, V)
        return self.layers(x)
