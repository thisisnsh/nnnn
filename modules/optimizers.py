import torch


def make_optimizer(model, learning_rate, betas, weight_decay):
    # matrices (linear weights, embeddings) get weight decay
    # vectors (biases, norm weights) don't
    decay_params = [param for param in model.parameters() if param.dim() >= 2]
    no_decay_params = [param for param in model.parameters() if param.dim() < 2]
    return torch.optim.AdamW(
        params=[
            {"params": decay_params, "weight_decay": weight_decay},
            {"params": no_decay_params, "weight_decay": 0.0},
        ],
        lr=learning_rate,
        betas=betas,
    )
