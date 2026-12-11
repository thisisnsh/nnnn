import math


def warmup_cosine(warmup_steps, steps, min_learning_rate_ratio):
    def lr_lambda(step):
        # 0 -> 1
        if step < warmup_steps:
            return step / warmup_steps
        progress = (step - warmup_steps) / (steps - warmup_steps)
        # 1 -> 0
        cosine = 0.5 * (1 + math.cos(math.pi * progress))
        # 1 -> min_learning_rate_ratio
        return min_learning_rate_ratio + (1 - min_learning_rate_ratio) * cosine

    return lr_lambda
