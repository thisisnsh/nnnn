import random

import torch


def read_text(path="inputs-shakespeare.txt"):
    with open(path, mode="r", encoding="utf-8") as f:
        return f.read()


def split_text(data, train_ratio=0.9):
    split = int(len(data) * train_ratio)
    return data[:split], data[split:]


def make_sequences(ids, sequence_length, step, shift=1):
    # x is N windows of T tokens, y is the same windows shifted by shift
    # shift=0 gives y = x (the encoder predicts the tokens at the same positions)
    ids = torch.tensor(ids, dtype=torch.long)
    if shift > 0:
        # (N, T)
        x = ids[:-shift].unfold(dimension=0, size=sequence_length, step=step)

        # (N, T)
        y = ids[shift:].unfold(dimension=0, size=sequence_length, step=step)
    else:
        # (N, T)
        x = ids.unfold(dimension=0, size=sequence_length, step=step)
        y = x
    return x, y


class ToyLanguage:
    def __init__(self):
        self.eos_token_id = 0
        self.nouns = "dog cat king queen river house tree bird horse ship town road child farmer soldier garden window door stone book".split()
        self.adjectives = (
            "small big red old young dark bright quiet cold warm brave tired".split()
        )
        self.verbs = "sees finds follows hears loves carries guards paints visits remembers calls helps".split()
        self.adverbs = "often never slowly quickly always gladly".split()
        self.determiners = "the a this every".split()
        self.conjunctions = "and but while because".split()
        self.source_words = (
            self.nouns
            + self.adjectives
            + self.verbs
            + self.adverbs
            + self.determiners
            + self.conjunctions
        )  # 58

        self.syllables = [
            consonant + vowel for consonant in "bdfgklmnprstvz" for vowel in "aeiou"
        ]
        self.made_up_words = [
            first + second for first in self.syllables for second in self.syllables
        ]
        self.target_words = random.Random(26).sample(
            self.made_up_words, k=len(self.source_words)
        )
        self.dictionary = dict(zip(self.source_words, self.target_words))

        # vocabulary, <eos> is eos_token_id
        self.source_ids = {
            word: index for index, word in enumerate(["<eos>"] + self.source_words)
        }
        self.target_ids = {
            word: index for index, word in enumerate(["<eos>"] + self.target_words)
        }
        self.source_vocab_size = len(self.source_ids)  # V = 59
        self.target_vocab_size = len(self.target_ids)  # V = 59

    # each function returns the source words and the same words in target order
    # target order: adjectives come after the noun
    def make_noun_phrase(self):
        determiner, noun = random.choice(self.determiners), random.choice(self.nouns)
        adjectives = random.sample(self.adjectives, k=random.choice([0, 1, 2]))
        return [determiner, *adjectives, noun], [determiner, noun, *adjectives]

    # target order: the adverb always comes right after the verb
    def make_clause(self):
        subject, subject_reordered = self.make_noun_phrase()
        object_, object_reordered = self.make_noun_phrase()
        verb = random.choice(self.verbs)
        adverb = random.choice(self.adverbs)
        kind = random.choice(["none", "before verb", "at the end"])
        if kind == "none":
            return (
                subject + [verb] + object_,
                subject_reordered + [verb] + object_reordered,
            )

        reordered = subject_reordered + [verb, adverb] + object_reordered
        if kind == "before verb":
            return subject + [adverb, verb] + object_, reordered
        return subject + [verb] + object_ + [adverb], reordered

    # clause_count clauses joined by conjunctions, only the target is translated
    def make_sentence(self, clause_count):
        source, reordered = self.make_clause()
        for _ in range(clause_count - 1):
            conjunction = random.choice(self.conjunctions)
            next_source, next_reordered = self.make_clause()
            source = source + [conjunction] + next_source
            reordered = reordered + [conjunction] + next_reordered
        return source, [self.dictionary[word] for word in reordered]

    def make_pairs(self, count, max_length, exclude=()):
        pairs = {}
        while len(pairs) < count:
            source, target = self.make_sentence(
                clause_count=random.randint(1, max_length // 5)
            )
            key = " ".join(source)
            if len(source) <= max_length and key not in exclude:
                pairs[key] = " ".join(target)
        return pairs

    # one group per length, so a batch never needs padding
    def group_by_length(self, pairs):
        groups = {}
        for source, target in pairs.items():
            source = [self.source_ids[word] for word in source.split()]
            target = [self.target_ids[word] for word in target.split()]
            groups.setdefault(len(source), []).append((source, target))
        # N = sentences of that length, both sides have S words
        # {S: ((N, S), (N, S))}
        return {
            length: (
                torch.tensor([source for source, _ in group]),
                torch.tensor([target for _, target in group]),
            )
            for length, group in sorted(groups.items())
        }

    # the paper's trick: the first source words end up close to the first target words
    def reverse_sources(self, data):
        return {length: (x.flip(1), y) for length, (x, y) in data.items()}
