import torch


def sample_rnn(model, tokenizer, prompt, max_output_length):
    # recurrent: feed the prompt once, then one token at a time with the carried state
    model.eval()
    with torch.inference_mode():
        tokens = tokenizer.encode(prompt)
        state = None

        i = torch.tensor([tokens], dtype=torch.long)

        while len(tokens) < max_output_length:
            logits, state = model(i, state)

            P = torch.softmax(input=logits[0, -1, :], dim=0)
            j = torch.multinomial(input=P, num_samples=1, replacement=True).item()
            tokens.append(j)

            i = torch.tensor([[j]], dtype=torch.long)

    return tokenizer.decode(tokens)


def sample_causal(model, tokenizer, prompt, max_output_length, sequence_len):
    # no state: re-read the last sequence_len tokens every step
    model.eval()
    with torch.inference_mode():
        tokens = tokenizer.encode(prompt)

        while len(tokens) < max_output_length:
            logits = model(torch.tensor([tokens[-sequence_len:]], dtype=torch.long))

            P = torch.softmax(input=logits[0, -1, :], dim=0)
            j = torch.multinomial(input=P, num_samples=1, replacement=True).item()
            tokens.append(j)

    return tokenizer.decode(tokens)
