import torch


def sample_recurrent(model, tokenizer, prompt, max_new_tokens):
    device = next(model.parameters()).device

    model.eval()
    with torch.inference_mode():
        # single batch input
        # (1, T)
        token_ids = torch.tensor(
            [tokenizer.encode(text=prompt)], dtype=torch.long, device=device
        )

        # recurrent: feed the prompt once, then only the newest token with the carried state
        input_ids = token_ids
        state = None

        for _ in range(max_new_tokens):
            # (1, T, V)
            logits, state = model(input_ids, state)

            # next token logits
            # (V,)
            logits = logits[0, -1, :]

            # (V,)
            probabilities = torch.softmax(logits, dim=-1)

            # (1,)
            next_token_id = torch.multinomial(
                probabilities, num_samples=1, replacement=True
            )

            # (1, 1)
            input_ids = next_token_id.view(1, 1)

            # (1, T + 1)
            token_ids = torch.cat([token_ids, input_ids], dim=1)

    return tokenizer.decode(ids=token_ids[0].tolist())


def sample(model, tokenizer, prompt, max_sequence_length, max_new_tokens):
    device = next(model.parameters()).device

    model.eval()
    with torch.inference_mode():
        # single batch input
        # (1, T)
        token_ids = torch.tensor(
            [tokenizer.encode(text=prompt)], dtype=torch.long, device=device
        )

        for _ in range(max_new_tokens):
            # no state: re-read at most the last max_sequence_length tokens every step
            # (1, T, V)
            logits = model(token_ids[:, -max_sequence_length:])

            # next token logits
            # (V,)
            logits = logits[0, -1, :]

            # (V,)
            probabilities = torch.softmax(logits, dim=-1)

            # (1,)
            next_token_id = torch.multinomial(
                probabilities, num_samples=1, replacement=True
            )

            token_ids = torch.cat([token_ids, next_token_id.view(1, 1)], dim=1)

    return tokenizer.decode(ids=token_ids[0].tolist())


def sample_top_k(
    model, tokenizer, prompt, max_sequence_length, max_new_tokens, temperature, k
):
    device = next(model.parameters()).device

    model.eval()
    with torch.inference_mode():
        # single batch input
        # (1, T)
        token_ids = torch.tensor(
            [tokenizer.encode(text=prompt)], dtype=torch.long, device=device
        )

        for _ in range(max_new_tokens):
            # (1, T, V)
            logits = model(token_ids[:, -max_sequence_length:])

            # next token logits
            # (V,)
            logits = logits[0, -1, :]

            # temperature scaling
            logits = logits / temperature

            # top-k sampling, masking the low-probability tokens with -inf
            # (k,)
            _, indices = torch.topk(input=logits, k=k, dim=-1)

            # (V,)
            masked_logits = torch.full_like(logits, fill_value=-torch.inf)
            masked_logits[indices] = logits[indices]

            # (V,)
            probabilities = torch.softmax(masked_logits, dim=-1)

            # (1,)
            next_token_id = torch.multinomial(
                probabilities, num_samples=1, replacement=True
            )

            token_ids = torch.cat([token_ids, next_token_id.view(1, 1)], dim=1)

    return tokenizer.decode(ids=token_ids[0].tolist())
