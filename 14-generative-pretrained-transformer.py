from importlib import import_module
import torch
import torch.nn as nn

attention = import_module("11-self-attention")


class SelfAttention(nn.Module):
    def __init__(self, embedding_size, head_size, sequence_len, dropout):
        super().__init__()

        self.head_size = head_size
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
        scores = scores.masked_fill(mask=~self.mask[:T, :T], value=float("-inf"))
        weights = torch.softmax(input=scores, dim=-1)

        return self.dropout(weights) @ value


class MultiHeadAttention(nn.Module):
    def __init__(self, embedding_size, head_count, sequence_len, dropout):
        super().__init__()
        self.heads = nn.ModuleList(
            [
                SelfAttention(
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
    def __init__(self, embedding_size, head_count, sequence_len, dropout):
        super().__init__()
        self.attention = MultiHeadAttention(
            embedding_size=embedding_size,
            head_count=head_count,
            sequence_len=sequence_len,
            dropout=dropout,
        )
        self.layer_norm1 = nn.LayerNorm(normalized_shape=embedding_size)
        self.feed_forward = FeedForward(embedding_size=embedding_size, dropout=dropout)
        self.layer_norm2 = nn.LayerNorm(normalized_shape=embedding_size)

    def forward(self, x):
        x = x + self.attention(self.layer_norm1(x))
        x = x + self.feed_forward(self.layer_norm2(x))
        return x


class Transformer(nn.Module):
    def __init__(
        self, vocab_size, embedding_size, sequence_len, head_count, layer_count, dropout
    ):
        super().__init__()
        self.layers = nn.Sequential(
            attention.TokenAndPositionEmbedding(
                vocab_size=vocab_size,
                embedding_size=embedding_size,
                sequence_len=sequence_len,
            ),
            nn.Sequential(
                *[
                    Block(
                        embedding_size=embedding_size,
                        head_count=head_count,
                        sequence_len=sequence_len,
                        dropout=dropout
                    )
                    for _ in range(layer_count)
                ]
            ),
            nn.LayerNorm(normalized_shape=embedding_size),
            nn.Linear(in_features=embedding_size, out_features=vocab_size),
        )

    def forward(self, x):
        return self.layers(x)


def generate(model, bp, prompt, max_tokens_length, sequence_len, temperature, k):
    model.eval()
    with torch.inference_mode():
        tokens = bp.encode(prompt)

        while len(tokens) < max_tokens_length:
            logits = model(torch.tensor([tokens[-sequence_len:]]))
            # next token logits
            logits = logits[0, -1, :]

            logits = logits / temperature
            _, indices = torch.topk(input=logits, k=k, dim=-1)
            masked_logits = torch.full_like(logits, -torch.inf)
            masked_logits[indices] = logits[indices]

            P = torch.softmax(input=masked_logits, dim=0)
            j = torch.multinomial(input=P, num_samples=1, replacement=True).item()
            tokens.append(j)

    return bp.decode(tokens)
