import random

import regex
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


# rows: B lists of token ids
def pad(rows, pad_token_id, device, bos_token_id=None, eos_token_id=None):
    start = [] if bos_token_id is None else [bos_token_id]
    end = [] if eos_token_id is None else [eos_token_id]
    rows = [start + list(row) + end for row in rows]
    length = max(len(row) for row in rows)
    # (B, longest row)
    return torch.tensor(
        [row + [pad_token_id] * (length - len(row)) for row in rows], device=device
    )


# BART's text infilling: replace a whole span with one mask
def infill(token_ids, mask_token_id, noise_ratio, span_mean):
    token_ids = list(token_ids)
    remaining = round(noise_ratio * len(token_ids))
    while remaining > 0:
        # a span of 0 tokens inserts a mask without removing anything
        span = min(int(torch.poisson(torch.tensor(span_mean))), remaining)
        start = random.randint(0, len(token_ids) - span)
        # spans never overlap
        if mask_token_id in token_ids[start : start + span]:
            continue
        token_ids[start : start + span] = [mask_token_id]
        remaining -= span
    return token_ids


# undo the spaces that wikitext puts around punctuation
def clean_wikitext(text):
    text = regex.sub(r" @(.)@ ", r"\1", text)
    text = regex.sub(r" ([.,;:!?)\]%])", r"\1", text)
    text = regex.sub(r"([(\[]) ", r"\1", text)
    return text.replace(" 's", "'s").replace(" 't", "'t")


# wikitext as (title, section, text) passages of passage_words words
# stops before article number article_count + 1
def read_wikitext_passages(path, passage_words, min_passage_words, article_count=None):
    passages = []
    title = section = ""
    titles = set()
    with open(path, encoding="utf-8") as f:
        for line in f:
            # " = Title = " starts an article, " = = Section = = " a section
            heading = regex.fullmatch(r" (=(?: =)*) (.+?) \1 \n", line)
            if heading:
                if heading[1] == "=":
                    if len(titles) == article_count:
                        break
                    title, section = clean_wikitext(heading[2]), ""
                    titles.add(title)
                elif heading[1] == "= =":
                    section = clean_wikitext(heading[2])
                continue
            words = clean_wikitext(line).split()
            for start in range(0, len(words), passage_words):
                chunk = words[start : start + passage_words]
                # skip a short leftover at the end of a paragraph
                if len(chunk) >= min_passage_words:
                    passages.append((title, section, " ".join(chunk)))
    return passages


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


class KnowledgeBase:
    def __init__(self, entity_count, seed):
        self.rng = random.Random(seed)
        self.values = {
            "color": "red blue green yellow purple orange teal pink brown grey white black golden silver scarlet violet".split(),
            "city": "verona padua mantua venice rome milan florence naples pisa vienna athens ephesus london paris dover york".split(),
            "job": "baker tailor sailor soldier farmer doctor painter smith cook gardener miller barber hunter singer poet priest".split(),
            "food": "bread cheese apples fish honey rice beans soup plums cherries onions eggs butter grapes figs nuts".split(),
            "pet": "dog cat horse goat sheep hawk raven fox rabbit mouse snake frog duck goose pig hen".split(),
        }
        # (first sentence of a passage, any later sentence)
        self.statements = {
            "color": ("the color of {name} is {value}.", "their color is {value}."),
            "city": ("{name} lives in {value}.", "they live in {value}."),
            "job": ("{name} works as a {value}.", "they work as a {value}."),
            "food": ("{name} eats {value}.", "they eat {value}."),
            "pet": ("the pet of {name} is a {value}.", "their pet is a {value}."),
            "friend": ("the friend of {name} is {value}.", "their friend is {value}."),
            "rival": ("the rival of {name} is {value}.", "their rival is {value}."),
        }
        self.questions = {
            "color": ["what is the color of {name}?", "which color does {name} have?"],
            "city": ["where does {name} live?", "in which city is the home of {name}?"],
            "job": ["what is the job of {name}?", "what does {name} do for work?"],
            "food": ["what does {name} eat?", "which food does {name} like?"],
            "pet": ["what is the pet of {name}?", "which animal does {name} keep?"],
        }
        self.names = self.make_names(entity_count)
        self.facts = [self.make_facts(index) for index in range(entity_count)]
        self.passages = [self.make_passage(index) for index in range(entity_count)]

    def make_names(self, count):
        consonants, vowels = "bdfgklmnprstvz", "aeiou"
        names = []
        while len(names) < count:
            name = "".join(
                self.rng.choice(letters)
                for letters in (consonants, vowels, consonants, vowels, consonants)
            )
            if name not in names:
                names.append(name)
        return names

    def make_facts(self, index):
        facts = {
            attribute: self.rng.choice(values)
            for attribute, values in self.values.items()
        }
        others = self.names[:index] + self.names[index + 1 :]
        facts["friend"], facts["rival"] = self.rng.sample(others, k=2)
        return facts

    def make_passage(self, index):
        attributes = self.rng.sample(list(self.statements), k=len(self.statements))
        sentences = []
        for position, attribute in enumerate(attributes):
            first, later = self.statements[attribute]
            template = first if position == 0 else later
            sentences.append(
                template.format(
                    name=self.names[index], value=self.facts[index][attribute]
                )
            )
        return " ".join(sentences)

    # every question about one person: (question, passage index, answer)
    def make_questions(self, index):
        return [
            (
                template.format(name=self.names[index]),
                index,
                self.facts[index][attribute],
            )
            for attribute, templates in self.questions.items()
            for template in templates
        ]
