import json
from collections import Counter
from itertools import chain

import regex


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
        return Counter(zip(ids, ids[1:]))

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
            stats = self._get_stats(ids=ids)
            frequent_pair = max(stats, key=stats.get)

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

    def _token_bytes(self):
        # token id -> its bytes, merged tokens are the bytes of their pair
        token_bytes = []
        for token in self.vocab:
            if len(token) == 1:
                token_bytes.append(bytes(token))
            else:
                token_bytes.append(token_bytes[token[0]] + token_bytes[token[1]])
        return token_bytes

    def decode(self, ids):
        token_bytes = self._token_bytes()
        return b"".join(token_bytes[i] for i in ids).decode("utf-8", errors="replace")


class WordPiece:
    def __init__(self, merge_count, pattern, special_tokens):
        self.merge_count = merge_count
        self.pattern = pattern
        self.special_tokens = special_tokens

        self.vocab = []
        self.token_to_id = {}

    def _score(self, pair_count, first_count, second_count):
        return pair_count / (first_count * second_count)

    def train(self, text):
        word_counts = Counter(regex.findall(pattern=self.pattern, string=text))
        splits = {
            word: [word[0]] + ["##" + char for char in word[1:]] for word in word_counts
        }
        self.vocab = self.special_tokens + sorted(set(chain(*splits.values())))
        for _ in range(self.merge_count):

            each_token_count = Counter()
            pair_token_count = Counter()

            for word, split in splits.items():
                count = word_counts[word]
                for token in split:
                    each_token_count[token] += count
                for pair in zip(split, split[1:]):
                    pair_token_count[pair] += count

            first, second = max(
                pair_token_count,
                key=lambda pair: self._score(
                    pair_token_count[pair],
                    each_token_count[pair[0]],
                    each_token_count[pair[1]],
                ),
            )

            new_token = first + second.removeprefix("##")
            self.vocab.append(new_token)

            # only words containing the first token can change
            for word, split in splits.items():
                if len(split) < 2 or first not in split:
                    continue
                new_split = []
                i = 0
                while i < len(split):
                    if (
                        i + 1 < len(split)
                        and split[i] == first
                        and split[i + 1] == second
                    ):
                        new_split.append(new_token)
                        i += 2
                    else:
                        new_split.append(split[i])
                        i += 1
                splits[word] = new_split

        self.token_to_id = {token: i for i, token in enumerate(self.vocab)}

    def _encode_word(self, word):
        ids = []

        start = 0
        while start < len(word):
            end = len(word)
            prefix = "##" if start > 0 else ""
            while end > start:
                token = prefix + word[start:end]
                if token in self.token_to_id:
                    ids.append(self.token_to_id[token])
                    break
                end -= 1
            else:
                return [self.token_to_id["[UNK]"]]
            start = end

        return ids

    def encode(self, text):
        ids = []
        words = regex.findall(pattern=self.pattern, string=text)
        for word in words:
            ids.extend(self._encode_word(word))
        return ids

    def decode(self, ids):
        text = ""
        for token_id in ids:
            token = self.vocab[token_id]
            if token.startswith("##"):
                text += token.removeprefix("##")
            else:
                text += " " + token
        return text.strip()


class GPT2Tokenizer:
    def __init__(self, path):
        with open(path + "vocab.json", encoding="utf-8") as f:
            self.token_to_id = json.load(f)
        self.id_to_token = {index: token for token, index in self.token_to_id.items()}
        with open(path + "merges.txt", encoding="utf-8") as f:
            # the first line is a version comment
            lines = f.read().split("\n")[1:]
        # an earlier merge has a lower rank
        self.ranks = {
            tuple(line.split()): rank for rank, line in enumerate(lines) if line
        }
        self.pattern = regex.compile(
            r"'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"
        )
        self.cache = {}

        # visible bytes stay as they are, the rest move to 256 and up
        printable = [*range(33, 127), *range(161, 173), *range(174, 256)]
        others = [byte for byte in range(256) if byte not in printable]
        self.byte_to_char = {byte: chr(byte) for byte in printable}
        self.byte_to_char |= {byte: chr(256 + i) for i, byte in enumerate(others)}
        self.char_to_byte = {char: byte for byte, char in self.byte_to_char.items()}

    def encode_word(self, word):
        tokens = [self.byte_to_char[byte] for byte in word.encode("utf-8")]
        while len(tokens) > 1:
            pairs = list(zip(tokens, tokens[1:]))
            best = min(pairs, key=lambda pair: self.ranks.get(pair, float("inf")))
            if best not in self.ranks:
                break
            i = pairs.index(best)
            tokens[i : i + 2] = [best[0] + best[1]]
        return [self.token_to_id[token] for token in tokens]

    def encode(self, text):
        token_ids = []
        for word in self.pattern.findall(text):
            if word not in self.cache:
                self.cache[word] = self.encode_word(word)
            token_ids.extend(self.cache[word])
        return token_ids

    def decode(self, token_ids):
        chars = "".join(self.id_to_token[token_id] for token_id in token_ids)
        return bytes(self.char_to_byte[char] for char in chars).decode(
            "utf-8", errors="replace"
        )
