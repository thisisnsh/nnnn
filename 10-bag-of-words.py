import torch
import torch.nn as nn


def train_model(model, optimizer, x_train, y_train, x_val, y_val, steps, batch_size):
    for step in range(steps):
        optimizer.zero_grad()

        batch = torch.randint(low=0, high=len(x_train), size=(batch_size,))
        x_batch = x_train[batch]
        y_batch = y_train[batch]
        train_logits = model(x_batch)
        train_loss = nn.functional.cross_entropy(
            input=train_logits.flatten(end_dim=1), target=y_batch.flatten()
        )

        if step % 1000 == 0 or step == steps - 1:
            model.eval()
            with torch.no_grad():
                val_logits = model(x_val)
                val_loss = nn.functional.cross_entropy(
                    input=val_logits.flatten(end_dim=1), target=y_val.flatten()
                )
                print(
                    f"Step {step}: train loss = {train_loss.item()}, val loss = {val_loss.item()}"
                )
            model.train()

        train_loss.backward()
        optimizer.step()


def generate(model, prompt, max_output_length, sequence_len, ctoi, itoc):
    # no state: re-read the last sequence_len chars every step
    model.eval()
    with torch.inference_mode():
        output = list(prompt)

        i = torch.tensor([[ctoi[ch] for ch in output]], dtype=torch.long)

        while len(output) < max_output_length:
            logits = model(i)

            P = torch.softmax(input=logits[0, -1, :], dim=0)
            j = torch.multinomial(input=P, num_samples=1, replacement=True).item()
            output.append(itoc[j])

            i = torch.tensor(
                [[ctoi[ch] for ch in output[-sequence_len:]]], dtype=torch.long
            )

    return "".join(output)
