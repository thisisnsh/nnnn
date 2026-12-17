import json

import torch
import torch.nn as nn


class GPT2Block(nn.Module):
    def __init__(self, embedding_size, head_count):
        super().__init__()
        self.head_count = head_count
        self.attention_norm = nn.LayerNorm(embedding_size)
        # (B, T, E) -> (B, T, 3E)
        self.query_key_value = nn.Linear(embedding_size, 3 * embedding_size)
        # (B, T, E) -> (B, T, E)
        self.attention_output = nn.Linear(embedding_size, embedding_size)
        self.feed_forward_norm = nn.LayerNorm(embedding_size)
        # (B, T, E) -> (B, T, 4E)
        self.feed_forward_in = nn.Linear(embedding_size, 4 * embedding_size)
        # (B, T, 4E) -> (B, T, E)
        self.feed_forward_out = nn.Linear(4 * embedding_size, embedding_size)

    # x: (B, T, E)
    def attend(self, x):
        batch_size, sequence_length, embedding_size = x.shape
        # (B, T, 3E) -> 3 x (B, T, E) -> 3 x (B, H, T, K)
        heads = [
            part.view(batch_size, sequence_length, self.head_count, -1).transpose(1, 2)
            for part in self.query_key_value(x).chunk(3, dim=-1)
        ]
        # 3 x (B, H, T, K) -> (B, H, T, K)
        output = nn.functional.scaled_dot_product_attention(*heads, is_causal=True)
        # (B, H, T, K) -> (B, T, H, K) -> (B, T, E)
        output = output.transpose(1, 2).reshape(
            batch_size, sequence_length, embedding_size
        )
        # (B, T, E) -> (B, T, E)
        return self.attention_output(output)

    # x: (B, T, E)
    def forward(self, x):
        # (B, T, E) -> (B, T, E)
        x = x + self.attend(self.attention_norm(x))
        # (B, T, E) -> (B, T, 4E)
        hidden = self.feed_forward_in(self.feed_forward_norm(x))
        # gpt-2 was trained with this approximation of gelu
        hidden = nn.functional.gelu(hidden, approximate="tanh")
        # (B, T, 4E) -> (B, T, E)
        return x + self.feed_forward_out(hidden)


class GPT2(nn.Module):
    def __init__(
        self, max_sequence_length, embedding_size, vocab_size, head_count, block_count
    ):
        super().__init__()
        # (B, T) -> (B, T, E)
        self.token_embedding = nn.Embedding(vocab_size, embedding_size)
        # (T,) -> (T, E)
        self.position_embedding = nn.Embedding(max_sequence_length, embedding_size)
        self.blocks = nn.ModuleList(
            [GPT2Block(embedding_size, head_count) for _ in range(block_count)]
        )
        self.norm = nn.LayerNorm(embedding_size)

    # last_count: how many positions at the end get logits
    # token_ids: (B, T)
    def forward(self, token_ids, last_count):
        # (T,)
        positions = torch.arange(token_ids.size(1), device=token_ids.device)
        # (B, T, E) + (T, E) -> (B, T, E)
        x = self.token_embedding(token_ids) + self.position_embedding(positions)
        for block in self.blocks:
            # (B, T, E) -> (B, T, E)
            x = block(x)
        # weight tying: the embedding matrix is the same as the output matrix
        # (B, last_count, E) @ (E, V) -> (B, last_count, V)
        return self.norm(x[:, -last_count:]) @ self.token_embedding.weight.T


NEW_NAMES = {
    "h.": "blocks.",
    "wte": "token_embedding",
    "wpe": "position_embedding",
    "ln_f": "norm",
    "ln_1": "attention_norm",
    "ln_2": "feed_forward_norm",
    "attn.c_attn": "query_key_value",
    "attn.c_proj": "attention_output",
    "mlp.c_fc": "feed_forward_in",
    "mlp.c_proj": "feed_forward_out",
}


def _read_safetensors(path):
    with open(path, mode="rb") as f:
        header_size = int.from_bytes(f.read(8), byteorder="little")
        header = json.loads(f.read(header_size))
        data = bytearray(f.read())

    weights = {}
    for name, info in header.items():
        if name == "__metadata__":
            continue
        start, end = info["data_offsets"]
        # 4 bytes per float32
        weights[name] = torch.frombuffer(
            data, dtype=torch.float32, count=(end - start) // 4, offset=start
        ).view(info["shape"])
    return weights


def load_gpt2(
    path, max_sequence_length, embedding_size, vocab_size, head_count, block_count
):
    weights = {}
    for name, weight in _read_safetensors(path + "model.safetensors").items():
        # the stored causal mask, not a weight
        if name.endswith(".attn.bias"):
            continue
        if ".c_" in name and weight.dim() == 2:
            # (in, out) -> (out, in)
            weight = weight.T
        for old, new in NEW_NAMES.items():
            name = name.replace(old, new)
        weights[name] = weight
    model = GPT2(
        max_sequence_length, embedding_size, vocab_size, head_count, block_count
    )
    model.load_state_dict(weights)
    return model
