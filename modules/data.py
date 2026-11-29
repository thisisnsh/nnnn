import torch


def read_text(path="inputs-shakespeare.txt"):
    with open(file=path, mode="r", encoding="utf-8") as f:
        return f.read()


def split_text(data, ratio=0.9):
    split = int(len(data) * ratio)
    return data[:split], data[split:]


def make_sequences(ids, sequence_len, step):
    # x is a window of tokens, y is the same window shifted by one
    ids = torch.tensor(ids, dtype=torch.long)
    x = ids[:-1].unfold(dimension=0, size=sequence_len, step=step)
    y = ids[1:].unfold(dimension=0, size=sequence_len, step=step)
    return x, y
