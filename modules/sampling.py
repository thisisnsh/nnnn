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
            # (1, T) -> (1, T, V)
            logits, state = model(input_ids, state)

            # next token logits
            # (1, T, V) -> (V,)
            logits = logits[0, -1, :]

            # (V,) -> (V,)
            probabilities = torch.softmax(logits, dim=-1)

            # (V,) -> (1,)
            next_token_id = torch.multinomial(
                probabilities, num_samples=1, replacement=True
            )

            # (1,) -> (1, 1)
            input_ids = next_token_id.view(1, 1)

            # (1, T), (1, 1) -> (1, T + 1)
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
            # (1, T) -> (1, T, V)
            logits = model(token_ids[:, -max_sequence_length:])

            # next token logits
            # (1, T, V) -> (V,)
            logits = logits[0, -1, :]

            # (V,) -> (V,)
            probabilities = torch.softmax(logits, dim=-1)

            # (V,) -> (1,)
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
            # (1, T) -> (1, T, V)
            logits = model(token_ids[:, -max_sequence_length:])

            # next token logits
            # (1, T, V) -> (V,)
            logits = logits[0, -1, :]

            # temperature scaling
            logits = logits / temperature

            # top-k sampling, masking the low-probability tokens with -inf
            # (V,) -> (k,)
            _, indices = torch.topk(input=logits, k=k, dim=-1)

            # (V,)
            masked_logits = torch.full_like(logits, fill_value=-torch.inf)
            masked_logits[indices] = logits[indices]

            # (V,) -> (V,)
            probabilities = torch.softmax(masked_logits, dim=-1)

            # (V,) -> (1,)
            next_token_id = torch.multinomial(
                probabilities, num_samples=1, replacement=True
            )

            token_ids = torch.cat([token_ids, next_token_id.view(1, 1)], dim=1)

    return tokenizer.decode(ids=token_ids[0].tolist())


# prompt_ids: (1, P)
def generate_greedy(model, prompt_ids, max_new_tokens, use_cache):
    # P + max_new_tokens <= max_sequence_length
    model.eval()
    with torch.no_grad():
        # (1, P)
        token_ids = prompt_ids

        if use_cache:
            caches = [{} for _ in model.blocks]
            # (1, P) -> (1, P, V)
            logits = model(token_ids, start_position=0, caches=caches)

        for _ in range(max_new_tokens):
            if not use_cache:
                # (1, T_so_far) -> (1, T_so_far, V)
                logits = model(token_ids)

            # (1, T_so_far, V) -> (1, 1)
            next_token_id = logits[:, -1, :].argmax(dim=-1, keepdim=True)
            # (1, T_so_far), (1, 1) -> (1, T_so_far + 1)
            token_ids = torch.cat([token_ids, next_token_id], dim=1)

            if use_cache:
                # (1, 1) -> (1, 1, V)
                logits = model(
                    next_token_id, start_position=token_ids.size(1) - 1, caches=caches
                )
    return token_ids
