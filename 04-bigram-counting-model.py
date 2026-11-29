def read_text(path="inputs-shakespeare.txt"):
    with open(file=path, mode="r", encoding="utf-8") as f:
        return f.read()


def split_text(data, ratio=0.9):
    split = int(len(data) * ratio)
    return data[:split], data[split:]


def build_vocab(data):
    chars = sorted(set(data))
    ctoi = {char: i for i, char in enumerate(iterable=chars)}
    itoc = dict(enumerate(iterable=chars))
    return ctoi, itoc
