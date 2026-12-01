import torch

# T: sequence length, V: vocab size


def sample_recurrent(model, tokenizer, prompt, max_new_tokens):
    device = next(model.parameters()).device

    model.eval()
    with torch.inference_mode():
        # single batch input
        token_ids = torch.tensor(
            [tokenizer.encode(text=prompt)], dtype=torch.long, device=device
        )  # (1, T)

        # recurrent: feed the prompt once, then only the newest token with the carried state
        input_ids = token_ids
        state = None

        for _ in range(max_new_tokens):
            logits, state = model(input_ids, state)  # (1, T, V)
            # next token logits
            logits = logits[0, -1, :]  # (V,)

            probabilities = torch.softmax(logits, dim=-1)  # (V,)
            next_token_id = torch.multinomial(
                probabilities, num_samples=1, replacement=True
            )  # (1,)

            input_ids = next_token_id.view(1, 1)  # (1, 1)
            token_ids = torch.cat([token_ids, input_ids], dim=1)  # (1, T + 1)

    return tokenizer.decode(ids=token_ids[0].tolist())


def sample(model, tokenizer, prompt, max_sequence_length, max_new_tokens):
    device = next(model.parameters()).device

    model.eval()
    with torch.inference_mode():
        # single batch input
        token_ids = torch.tensor(
            [tokenizer.encode(text=prompt)], dtype=torch.long, device=device
        )  # (1, T)

        for _ in range(max_new_tokens):
            # no state: re-read at most the last max_sequence_length tokens every step
            logits = model(token_ids[:, -max_sequence_length:])  # (1, T, V)
            # next token logits
            logits = logits[0, -1, :]  # (V,)

            probabilities = torch.softmax(logits, dim=-1)  # (V,)
            next_token_id = torch.multinomial(
                probabilities, num_samples=1, replacement=True
            )  # (1,)

            token_ids = torch.cat([token_ids, next_token_id.view(1, 1)], dim=1)

    return tokenizer.decode(ids=token_ids[0].tolist())


def sample_top_k(
    model, tokenizer, prompt, max_sequence_length, max_new_tokens, temperature, k
):
    device = next(model.parameters()).device

    model.eval()
    with torch.inference_mode():
        # single batch input
        token_ids = torch.tensor(
            [tokenizer.encode(text=prompt)], dtype=torch.long, device=device
        )  # (1, T)

        for _ in range(max_new_tokens):
            logits = model(token_ids[:, -max_sequence_length:])  # (1, T, V)
            # next token logits
            logits = logits[0, -1, :]  # (V,)

            # temperature scaling
            logits = logits / temperature

            # top-k sampling, masking the low-probability tokens with -inf
            _, indices = torch.topk(input=logits, k=k, dim=-1)  # (k,)
            masked_logits = torch.full_like(logits, fill_value=-torch.inf)  # (V,)
            masked_logits[indices] = logits[indices]

            probabilities = torch.softmax(masked_logits, dim=-1)  # (V,)
            next_token_id = torch.multinomial(
                probabilities, num_samples=1, replacement=True
            )  # (1,)

            token_ids = torch.cat([token_ids, next_token_id.view(1, 1)], dim=1)

    return tokenizer.decode(ids=token_ids[0].tolist())
