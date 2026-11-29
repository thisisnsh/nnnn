import torch
import torch.nn as nn


def make_sequences(ids, sequence_len, step):
    # x is a window of tokens, y is the same window shifted by one
    ids = torch.tensor(ids, dtype=torch.long)
    x = ids[:-1].unfold(dimension=0, size=sequence_len, step=step)
    y = ids[1:].unfold(dimension=0, size=sequence_len, step=step)
    return x, y


def train_model(model, optimizer, x_train, y_train, x_val, y_val, steps, batch_size):
    for step in range(steps):
        optimizer.zero_grad()

        batch = torch.randint(low=0, high=len(x_train), size=(batch_size,))
        x_batch = x_train[batch]
        y_batch = y_train[batch]
        train_logits, _ = model(x_batch)
        train_loss = nn.functional.cross_entropy(
            input=train_logits.flatten(end_dim=1), target=y_batch.flatten()
        )

        if step % 1000 == 0 or step == steps - 1:
            model.eval()
            with torch.no_grad():
                val_logits, _ = model(x_val)
                val_loss = nn.functional.cross_entropy(
                    input=val_logits.flatten(end_dim=1), target=y_val.flatten()
                )
                print(
                    f"Step {step}: train loss = {train_loss.item()}, val loss = {val_loss.item()}"
                )
            model.train()

        train_loss.backward()
        optimizer.step()


def generate(model, prompt, max_output_length, ctoi, itoc):
    # recurrent: feed the prompt once, then one char at a time with the carried state
    model.eval()
    with torch.inference_mode():
        output = list(prompt)
        state = None

        i = torch.tensor([[ctoi[ch] for ch in output]], dtype=torch.long)

        while len(output) < max_output_length:
            logits, state = model(i, state)

            P = torch.softmax(input=logits[0, -1, :], dim=0)
            j = torch.multinomial(input=P, num_samples=1, replacement=True).item()
            output.append(itoc[j])

            i = torch.tensor([[ctoi[output[-1]]]], dtype=torch.long)

    return "".join(output)
