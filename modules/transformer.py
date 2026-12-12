import torch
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


class BertEmbedding(nn.Module):
    def __init__(self, max_sequence_length, embedding_size, vocab_size, dropout):
        super().__init__()
        self.max_sequence_length = max_sequence_length
        self.embedding_size = embedding_size
        self.vocab_size = vocab_size

        self.token_embedding = nn.Embedding(vocab_size, embedding_size)
        self.position_embedding = nn.Embedding(max_sequence_length, embedding_size)
        self.segment_embedding = nn.Embedding(2, embedding_size)
        self.layer_norm = nn.LayerNorm(embedding_size)
        self.dropout = nn.Dropout(dropout)

    # token_ids: (B, T), segment_ids: (B, T)
    def forward(self, token_ids, segment_ids):
        # (T,)
        positions = torch.arange(token_ids.size(1), device=token_ids.device)

        # (B, T, E) + (T, E) + (B, T, E) -> (B, T, E)
        embedding = (
            self.token_embedding(token_ids)
            + self.position_embedding(positions)
            + self.segment_embedding(segment_ids)
        )
        embedding = self.layer_norm(embedding)
        embedding = self.dropout(embedding)
        return embedding


class BertLayer(nn.Module):
    def __init__(self, max_sequence_length, embedding_size, head_count, dropout):
        super().__init__()
        self.max_sequence_length = max_sequence_length
        self.embedding_size = embedding_size
        self.head_count = head_count
        self.dropout = dropout

        self.attention = attention.MultiHeadAttention(
            max_sequence_length=max_sequence_length,
            embedding_size=embedding_size,
            head_count=head_count,
            dropout=dropout,
            causal=False,
        )
        self.attention_norm = nn.LayerNorm(embedding_size)
        self.feed_forward = nn.Sequential(
            nn.Linear(embedding_size, 4 * embedding_size),
            nn.GELU(),
            nn.Linear(4 * embedding_size, embedding_size),
            nn.Dropout(dropout),
        )
        self.feed_forward_norm = nn.LayerNorm(embedding_size)

    # x: (B, T, E), padding_mask: (B, T)
    def forward(self, x, padding_mask):
        # post-norm, as in the paper: add the residual, then normalize
        # (B, T, E) -> (B, T, E)
        x = self.attention_norm(x + self.attention(x, padding_mask=padding_mask))
        x = self.feed_forward_norm(x + self.feed_forward(x))
        return x


class Bert(nn.Module):
    def __init__(
        self,
        max_sequence_length,
        embedding_size,
        vocab_size,
        head_count,
        block_count,
        dropout,
        pad_token_id,
    ):
        super().__init__()
        self.max_sequence_length = max_sequence_length
        self.embedding_size = embedding_size
        self.vocab_size = vocab_size
        self.head_count = head_count
        self.block_count = block_count
        self.dropout = dropout
        self.pad_token_id = pad_token_id

        self.embedding = BertEmbedding(
            max_sequence_length, embedding_size, vocab_size, dropout
        )
        self.layers = nn.ModuleList(
            [
                BertLayer(max_sequence_length, embedding_size, head_count, dropout)
                for _ in range(block_count)
            ]
        )
        self.pooler = nn.Sequential(
            nn.Linear(embedding_size, embedding_size),
            nn.Tanh(),
        )
        self.mlm_transform = nn.Sequential(
            nn.Linear(embedding_size, embedding_size),
            nn.GELU(),
            nn.LayerNorm(embedding_size),
        )
        self.mlm_bias = nn.Parameter(torch.zeros(vocab_size))
        self.nsp_head = nn.Linear(embedding_size, 2)

    # token_ids: (B, T), segment_ids: (B, T)
    def encode(self, token_ids, segment_ids):
        # (B, T), (B, T) -> (B, T, E)
        hidden = self.embedding(token_ids, segment_ids)

        # True where the key is [PAD]
        # (B, T) -> (B, T)
        padding_mask = token_ids == self.pad_token_id
        for layer in self.layers:
            # (B, T, E) -> (B, T, E)
            hidden = layer(hidden, padding_mask=padding_mask)

        # the [CLS] position
        # (B, T, E) -> (B, E)
        pooled = self.pooler(hidden[:, 0])
        return hidden, pooled

    def forward(self, token_ids, segment_ids):
        hidden, pooled = self.encode(token_ids, segment_ids)
        # weight tying
        # (B, T, E) @ (E, V) + (V,) -> (B, T, V)
        mlm_logits = (
            self.mlm_transform(hidden) @ self.embedding.token_embedding.weight.T
            + self.mlm_bias
        )
        # (B, E) -> (B, 2)
        nsp_logits = self.nsp_head(pooled)
        return mlm_logits, nsp_logits


class BartEmbedding(nn.Module):
    def __init__(self, max_sequence_length, embedding_size, token_embedding, dropout):
        super().__init__()
        self.token_embedding = token_embedding
        self.position_embedding = nn.Embedding(max_sequence_length, embedding_size)
        self.norm = nn.LayerNorm(embedding_size)
        self.dropout = nn.Dropout(dropout)

    # token_ids: (B, T)
    def forward(self, token_ids):
        # (T,)
        positions = torch.arange(token_ids.size(1), device=token_ids.device)
        # (B, T, E) + (T, E) -> (B, T, E)
        x = self.token_embedding(token_ids) + self.position_embedding(positions)
        return self.dropout(self.norm(x))


class BartLayer(nn.Module):
    def __init__(
        self, max_sequence_length, embedding_size, head_count, dropout, is_decoder
    ):
        super().__init__()
        self.is_decoder = is_decoder

        self.self_attention = attention.MultiHeadAttention(
            max_sequence_length, embedding_size, head_count, dropout, causal=is_decoder
        )
        self.self_attention_norm = nn.LayerNorm(embedding_size)

        self.cross_attention = None
        if is_decoder:
            self.cross_attention = attention.MultiHeadAttention(
                max_sequence_length, embedding_size, head_count, dropout, causal=False
            )
            self.cross_attention_norm = nn.LayerNorm(embedding_size)

        # (B, T, E) -> (B, T, 4E) -> (B, T, E)
        self.feed_forward = nn.Sequential(
            nn.Linear(embedding_size, 4 * embedding_size),
            nn.GELU(),
            nn.Linear(4 * embedding_size, embedding_size),
            nn.Dropout(dropout),
        )
        self.feed_forward_norm = nn.LayerNorm(embedding_size)

    # x: (B, T, E), memory: (B, S, E), padding_mask: (B, S)
    def forward(self, x, memory=None, padding_mask=None):
        if not self.is_decoder:
            # (B, S, E) -> (B, S, E)
            x = self.self_attention_norm(
                x + self.self_attention(x, padding_mask=padding_mask)
            )
        else:
            # self attention is causal, so padding mask is not needed
            # (B, T, E) -> (B, T, E)
            x = self.self_attention_norm(x + self.self_attention(x))
            # (B, T, E), (B, S, E) -> (B, T, E)
            x = self.cross_attention_norm(
                x + self.cross_attention(x, memory=memory, padding_mask=padding_mask)
            )
        return self.feed_forward_norm(x + self.feed_forward(x))


class Bart(nn.Module):
    def __init__(
        self,
        max_sequence_length,
        embedding_size,
        vocab_size,
        head_count,
        block_count,
        dropout,
        pad_token_id,
    ):
        super().__init__()
        self.pad_token_id = pad_token_id
        self.token_embedding = nn.Embedding(vocab_size, embedding_size)
        self.encoder_embedding = BartEmbedding(
            max_sequence_length, embedding_size, self.token_embedding, dropout
        )
        self.decoder_embedding = BartEmbedding(
            max_sequence_length, embedding_size, self.token_embedding, dropout
        )
        self.encoder_layers = nn.ModuleList(
            [
                BartLayer(
                    max_sequence_length,
                    embedding_size,
                    head_count,
                    dropout,
                    is_decoder=False,
                )
                for _ in range(block_count)
            ]
        )
        self.decoder_layers = nn.ModuleList(
            [
                BartLayer(
                    max_sequence_length,
                    embedding_size,
                    head_count,
                    dropout,
                    is_decoder=True,
                )
                for _ in range(block_count)
            ]
        )
        self.output_bias = nn.Parameter(torch.zeros(vocab_size))
        self.apply(self.init_weights)

    def init_weights(self, module, init_std=0.02):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=init_std)
        if isinstance(module, nn.Linear) and module.bias is not None:
            nn.init.zeros_(module.bias)

    # source: (B, S)
    def encode(self, source):
        # True where the source is padding
        # (B, S)
        padding_mask = source == self.pad_token_id
        # (B, S) -> (B, S, E)
        x = self.encoder_embedding(source)
        for layer in self.encoder_layers:
            x = layer(x, padding_mask=padding_mask)
        return x, padding_mask

    # decoder_input: (B, T), memory: (B, S, E), padding_mask: (B, S)
    def decode(self, decoder_input, memory, padding_mask):
        # (B, T) -> (B, T, E)
        x = self.decoder_embedding(decoder_input)
        for layer in self.decoder_layers:
            x = layer(x, memory=memory, padding_mask=padding_mask)
        return x

    def to_logits(self, hidden):
        # weight tying: the embedding matrix is the same as the output matrix
        # (B, T, E) @ (E, V) -> (B, T, V)
        return hidden @ self.token_embedding.weight.T + self.output_bias

    # source: (B, S), decoder_input: (B, T)
    def forward(self, source, decoder_input):
        memory, padding_mask = self.encode(source)
        return self.to_logits(self.decode(decoder_input, memory, padding_mask))
