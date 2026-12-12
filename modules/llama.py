import torch.nn as nn

from modules import activations, attention, embeddings, normalizations


class LlamaBlock(nn.Module):
    def __init__(
        self, embedding_size, head_count, kv_head_count, feed_forward_size, norm_eps
    ):
        super().__init__()
        self.attention_norm = normalizations.RMSNorm(
            embedding_size=embedding_size, eps=norm_eps
        )
        self.attention = attention.GroupedQueryAttention(
            embedding_size=embedding_size,
            head_count=head_count,
            kv_head_count=kv_head_count,
        )
        self.feed_forward_norm = normalizations.RMSNorm(
            embedding_size=embedding_size, eps=norm_eps
        )
        self.feed_forward = activations.SwiGLU(
            embedding_size=embedding_size, feed_forward_size=feed_forward_size
        )

    def forward(self, x, cos, sin, start_position, cache=None):
        # (B, T, E) -> (B, T, E)
        x = x + self.attention(
            self.attention_norm(x),
            cos=cos,
            sin=sin,
            start_position=start_position,
            cache=cache,
        )
        # (B, T, E) -> (B, T, E)
        x = x + self.feed_forward(self.feed_forward_norm(x))
        return x


class Llama(nn.Module):
    def __init__(
        self,
        max_sequence_length,
        embedding_size,
        vocab_size,
        head_count,
        kv_head_count,
        block_count,
        feed_forward_size,
        rope_base,
        norm_eps,
    ):
        super().__init__()
        # (B, T) -> (B, T, E)
        self.token_embedding = nn.Embedding(vocab_size, embedding_size)

        self.blocks = nn.ModuleList(
            [
                LlamaBlock(
                    embedding_size=embedding_size,
                    head_count=head_count,
                    kv_head_count=kv_head_count,
                    feed_forward_size=feed_forward_size,
                    norm_eps=norm_eps,
                )
                for _ in range(block_count)
            ]
        )

        self.norm = normalizations.RMSNorm(embedding_size=embedding_size, eps=norm_eps)
        # (B, T, E) -> (B, T, V)
        self.output = nn.Linear(embedding_size, vocab_size, bias=False)

        # (T, K/2) each
        cos, sin = embeddings.rope_angles(
            max_sequence_length=max_sequence_length,
            head_size=embedding_size // head_count,
            base=rope_base,
        )
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)

    def forward(self, token_ids, start_position=0, caches=None):
        # (B, T) -> (B, T, E)
        x = self.token_embedding(token_ids)
        for index, block in enumerate(self.blocks):
            cache = caches[index] if caches is not None else None
            # (B, T, E) -> (B, T, E)
            x = block(
                x,
                cos=self.cos,
                sin=self.sin,
                start_position=start_position,
                cache=cache,
            )
        # (B, T, E) -> (B, T, V)
        return self.output(self.norm(x))
