import torch

# N: number of windows, T: sequence length


def read_text(path="inputs-shakespeare.txt"):
    with open(path, mode="r", encoding="utf-8") as f:
        return f.read()


def split_text(data, train_ratio=0.9):
    split = int(len(data) * train_ratio)
    return data[:split], data[split:]


def make_sequences(ids, sequence_length, step, shift=1):
    # x is a window of tokens, y is the same window shifted by shift
    # shift=0 gives y = x (the encoder predicts the tokens at the same positions)
    ids = torch.tensor(ids, dtype=torch.long)
    if shift > 0:
        x = ids[:-shift].unfold(dimension=0, size=sequence_length, step=step)  # (N, T)
        y = ids[shift:].unfold(dimension=0, size=sequence_length, step=step)  # (N, T)
    else:
        x = ids.unfold(dimension=0, size=sequence_length, step=step)  # (N, T)
        y = x
    return x, y
