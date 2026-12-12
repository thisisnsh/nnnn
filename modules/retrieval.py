import regex
import torch


class BM25:
    def __init__(self, passages, k1, b):
        rows = [self.split_words(passage) for passage in passages]
        words = sorted({word for row in rows for word in row})
        self.word_ids = {word: index for index, word in enumerate(words)}

        # how often each passage uses each word
        # (N, V)
        counts = torch.stack([self.count_words(row) for row in rows])

        # number of passages that contain each word
        # (N, V) -> (V,)
        passage_counts = (counts > 0).sum(dim=0)
        # (V,) -> (V,)
        idf = torch.log(1 + (len(rows) - passage_counts + 0.5) / (passage_counts + 0.5))

        # (N, V) -> (N, 1)
        lengths = counts.sum(dim=1, keepdim=True)
        length_penalty = 1 - b + b * lengths / lengths.mean()

        # (V,) * (N, V) / (N, V) -> (N, V)
        self.weights = idf * counts * (k1 + 1) / (counts + k1 * length_penalty)

    def split_words(self, text):
        return regex.findall(pattern=r"\p{L}+", string=text)

    def count_words(self, words):
        ids = [self.word_ids[word] for word in words if word in self.word_ids]
        # (V,)
        return torch.bincount(
            torch.tensor(ids, dtype=torch.long), minlength=len(self.word_ids)
        ).float()

    def score(self, texts):
        # (B, V)
        counts = torch.stack([self.count_words(self.split_words(t)) for t in texts])
        # (B, V) @ (V, N) -> (B, N)
        return counts @ self.weights.T
