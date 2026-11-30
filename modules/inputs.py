import torch


def read_text(path="inputs-shakespeare.txt"):
    with open(path, mode="r", encoding="utf-8") as f:
        return f.read()


def split_text(data, ratio=0.9):
    split = int(len(data) * ratio)
    return data[:split], data[split:]


def make_sequences(ids, sequence_len, step, shift=1):
    # x is a window of tokens, y is the same window shifted by one
    ids = torch.tensor(ids, dtype=torch.long)
    if shift > 0:
        x = ids[:-shift].unfold(dimension=0, size=sequence_len, step=step)
        y = ids[shift:].unfold(dimension=0, size=sequence_len, step=step)
    else:
        x = ids.unfold(dimension=0, size=sequence_len, step=step)
        y = x
    return x, y
