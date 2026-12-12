import torch
import torch.nn as nn


def train_recurrent(
    model, optimizer, x_train, y_train, x_val, y_val, batch_size, steps
):
    for step in range(steps):
        optimizer.zero_grad()

        # create batches
        batch = torch.randint(low=0, high=len(x_train), size=(batch_size,))

        # (N, T) -> (B, T) each
        x_batch, y_batch = x_train[batch], y_train[batch]

        # forward pass
        # (B, T) -> (B, T, V)
        train_logits, _ = model(x_batch)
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

        # (N, T) -> (B, T) each
        x_batch, y_batch = x_train[batch], y_train[batch]

        # mask tokens for encoder
        if mask_tokens:
            x_batch, y_batch = mask_tokens(x_batch)

        x_batch, y_batch = x_batch.to(device), y_batch.to(device)

        # forward pass
        # (B, T) -> (B, T, V)
        train_logits = model(x_batch)

        # (B * T, V), (B * T,) -> ()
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

                    # (B, T, V) -> (B, T)
                    predicted = val_logits.argmax(dim=-1)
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


def train_mixture_of_experts(
    model, optimizer, scheduler, x_train, y_train, x_val, y_val, batch_size, steps, eval_interval, # fmt: skip
    gradient_clip, balance_weight, checkpoint_dict, checkpoint_path, # fmt: skip
):
    device = next(model.parameters()).device

    # initialize the best validation loss to save the best model
    best_val_loss = float("inf")

    x_val, y_val = x_val.to(device), y_val.to(device)

    for step in range(steps):
        optimizer.zero_grad()

        # (B,)
        batch = torch.randint(low=0, high=len(x_train), size=(batch_size,))
        # (N, T) -> (B, T) each
        x_batch, y_batch = x_train[batch].to(device), y_train[batch].to(device)

        # (B, T) -> (B, T, V)
        logits = model(x_batch)
        cross_entropy = nn.functional.cross_entropy(
            input=logits.flatten(end_dim=1), target=y_batch.flatten()
        )
        balance_loss = model.balance_loss()
        # contribute balance loss by a factor of balance weight to the total loss
        train_loss = cross_entropy + balance_weight * balance_loss

        if step % eval_interval == 0 or step == steps - 1:
            model.eval()
            with torch.no_grad():
                val_logits = model(x_val)
                val_loss = nn.functional.cross_entropy(
                    input=val_logits.flatten(end_dim=1), target=y_val.flatten()
                )
                # share of layer 0 picks per expert
                layer_indices = model.blocks[0].mixture_of_experts.expert_indices
                # (N, k) -> (R,)
                share = (
                    torch.bincount(layer_indices.flatten()).float()
                    / layer_indices.numel()
                )
            model.train()
            print(
                f"step: {step}, cross_entropy: {cross_entropy.item():.3f}, "
                f"balance: {balance_loss.item():.3f}, "
                f"val_loss: {val_loss.item():.3f}, "
                f"layer 0 max/min share: {share.max().item():.3f}/{share.min().item():.3f}"
            )
            if val_loss.item() < best_val_loss:
                best_val_loss = val_loss.item()
                torch.save(
                    {"model": model.state_dict(), **checkpoint_dict}, checkpoint_path
                )

        # backward pass
        train_loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=gradient_clip)
        # update parameters
        optimizer.step()
        # update learning rate
        scheduler.step()
