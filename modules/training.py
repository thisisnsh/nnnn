import torch
import torch.nn as nn

# B: batch size, T: sequence length, V: vocab size


def train_recurrent(
    model, optimizer, x_train, y_train, x_val, y_val, batch_size, steps
):
    for step in range(steps):
        optimizer.zero_grad()

        # create batches
        batch = torch.randint(low=0, high=len(x_train), size=(batch_size,))
        x_batch, y_batch = x_train[batch], y_train[batch]  # (B, T)

        # forward pass
        train_logits, _ = model(x_batch)  # (B, T, V)
        train_loss = nn.functional.cross_entropy(
            input=train_logits.flatten(end_dim=1), target=y_batch.flatten()
        )

        # evaluation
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

        # backward pass
        train_loss.backward()

        # update parameters
        optimizer.step()


def train(
    model, optimizer, x_train, y_train, x_val, y_val, batch_size, steps, # fmt: skip
    mask_tokens=None, checkpoint_dict=None, checkpoint_path=None # fmt: skip
):
    device = next(model.parameters()).device

    # initialize the best validation loss to save the best model
    best_val_loss = float("inf")

    # mask tokens for encoder
    if mask_tokens:
        x_val, y_val = mask_tokens(x_val)

    x_val, y_val = x_val.to(device), y_val.to(device)

    for step in range(steps):
        optimizer.zero_grad()

        # create batches
        batch = torch.randint(low=0, high=len(x_train), size=(batch_size,))
        x_batch, y_batch = x_train[batch], y_train[batch]  # (B, T)

        # mask tokens for encoder
        if mask_tokens:
            x_batch, y_batch = mask_tokens(x_batch)

        x_batch, y_batch = x_batch.to(device), y_batch.to(device)

        # forward pass
        train_logits = model(x_batch)  # (B, T, V)
        # (B * T, V) logits against (B * T,) targets
        train_loss = nn.functional.cross_entropy(
            input=train_logits.flatten(end_dim=1), target=y_batch.flatten()
        )

        # evaluation
        if step % 1000 == 0 or step == steps - 1:
            model.eval()
            with torch.no_grad():
                val_logits = model(x_val)
                val_loss = nn.functional.cross_entropy(
                    input=val_logits.flatten(end_dim=1), target=y_val.flatten()
                )
                # print the train and val loss
                print(
                    f"Step {step}: train loss = {train_loss.item()}, val loss = {val_loss.item()}"
                )

                # calculate the masked accuracy
                if mask_tokens:
                    positions = y_val != -100
                    predicted = val_logits.argmax(dim=-1)  # (B, T)
                    accuracy = (predicted[positions] == y_val[positions]).float().mean()
                    print(f"Step {step}: masked accuracy: {accuracy.item()}")

                # save the best model
                if (
                    checkpoint_dict
                    and checkpoint_path
                    and val_loss.item() < best_val_loss
                ):
                    best_val_loss = val_loss.item()
                    torch.save(
                        {"model": model.state_dict(), **checkpoint_dict},
                        checkpoint_path,
                    )

            model.train()

        # backward pass
        train_loss.backward()

        # update parameters
        optimizer.step()
