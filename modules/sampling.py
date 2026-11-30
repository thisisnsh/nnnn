import torch


def sample_recurrent(model, tokenizer, prompt, max_output_length):
    # recurrent: feed the prompt once, then one token at a time with the carried state
    model.eval()
    with torch.inference_mode():
        tokens = tokenizer.encode(text=prompt)
        state = None

        i = torch.tensor([tokens], dtype=torch.long)

        while len(tokens) < max_output_length:
            logits, state = model(i, state)

            P = torch.softmax(logits[0, -1, :], dim=0)
            j = torch.multinomial(P, num_samples=1, replacement=True).item()
            tokens.append(j)

            i = torch.tensor([[j]], dtype=torch.long)

    return tokenizer.decode(ids=tokens)


def sample(model, tokenizer, prompt, max_output_length, sequence_len):
    # no state: re-read the last sequence_len tokens every step
    model.eval()
    with torch.inference_mode():
        tokens = tokenizer.encode(text=prompt)

        while len(tokens) < max_output_length:
            logits = model(torch.tensor([tokens[-sequence_len:]], dtype=torch.long))

            P = torch.softmax(logits[0, -1, :], dim=0)
            j = torch.multinomial(P, num_samples=1, replacement=True).item()
            tokens.append(j)

    return tokenizer.decode(ids=tokens)


def sample_top_k(
    model, tokenizer, prompt, max_tokens_length, sequence_len, temperature, k
):
    model.eval()
    with torch.inference_mode():
        tokens = tokenizer.encode(text=prompt)

        while len(tokens) < max_tokens_length:
            logits = model(torch.tensor([tokens[-sequence_len:]]))
            # next token logits
            logits = logits[0, -1, :]

            logits = logits / temperature
            _, indices = torch.topk(input=logits, k=k, dim=-1)
            masked_logits = torch.full_like(logits, fill_value=-torch.inf)
            masked_logits[indices] = logits[indices]

            P = torch.softmax(masked_logits, dim=0)
            j = torch.multinomial(P, num_samples=1, replacement=True).item()
            tokens.append(j)

    return tokenizer.decode(ids=tokens)
