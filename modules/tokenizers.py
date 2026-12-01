from collections import Counter


class CharTokenizer:
    def __init__(self):
        self.vocab = []
        self.ctoi = {}
        self.itoc = {}

    def train(self, text):
        self.vocab = sorted(set(text))
        self.ctoi = {char: i for i, char in enumerate(self.vocab)}
        self.itoc = dict(enumerate(self.vocab))

    def encode(self, text):
        return [self.ctoi[ch] for ch in text]

    def decode(self, ids):
        return "".join(self.itoc[i] for i in ids)


class BytePairEncoding:
    def __init__(self, merge_count):
        self.merge_count = merge_count
        self.vocab = []

    def _get_stats(self, ids):
        stats = Counter(zip(ids, ids[1:]))
        return sorted(stats.items(), key=lambda x: x[1], reverse=True)

    def _merge(self, ids, pair, new_id):
        new_ids = []
        i = 0
        while i < len(ids):
            if i + 1 < len(ids) and ids[i] == pair[0] and ids[i + 1] == pair[1]:
                new_ids.append(new_id)
                i += 1
            else:
                new_ids.append(ids[i])
            i += 1
        return new_ids

    def train(self, text):
        ids = list(text.encode("utf-8"))

        self.vocab = [(i,) for i in range(256)]

        for _ in range(self.merge_count):
            frequent_pair = self._get_stats(ids=ids)[0][0]

            new_id = len(self.vocab)
            ids = self._merge(ids=ids, pair=frequent_pair, new_id=new_id)

            self.vocab.append(frequent_pair)

    def encode(self, text):
        ids = list(text.encode("utf-8"))

        i = 0
        while i < len(self.vocab):
            if len(self.vocab[i]) == 1:
                i += 1
                continue
            ids = self._merge(ids=ids, pair=self.vocab[i], new_id=i)
            i += 1

        return ids

    def decode(self, ids):
        for _ in range(self.merge_count):
            output = []
            i = 0
            while i < len(ids):
                output.extend(self.vocab[ids[i]])
                i += 1
            ids = output

        return bytes(ids).decode("utf-8", errors="replace")
