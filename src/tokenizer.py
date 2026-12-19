"""Byte BPE with word-boundary pretokenization and train-only character IDs."""

import json
import re
from collections import Counter, defaultdict
from functools import cached_property, lru_cache
from itertools import pairwise
from pathlib import Path

pieces = re.compile(r" ?\w+| ?[^\w\s]+|[^\S ]| ")


def merge(ids, pair, new):
    result = []
    i = 0
    while i < len(ids):
        if ids[i : i + 2] == pair:
            result.append(new)
            i += 2
        else:
            result.append(ids[i])
            i += 1
    return tuple(result)


class Tokenizer:
    def __init__(self, merges=(), alphabet=None):
        self.alphabet = alphabet
        self.ranks = {tuple(pair): i + 256 for i, pair in enumerate(merges)}
        self.table = [bytes([i]) for i in range(256)]
        for a, b in self.ranks:
            self.table.append(self.table[a] + self.table[b])
        # Reserve byte fallback for previously unseen Unicode characters.
        if alphabet is not None:
            self.chars = {c: i + 256 for i, c in enumerate(alphabet)}
            self.table.extend(c.encode() for c in alphabet)
        self.eod = len(self.table)
        self.size = self.eod + 1

    @classmethod
    def fit(cls, text, size=4096, character=False):
        if character:
            return cls(alphabet=sorted(set(text)))
        counts = Counter(pieces.findall(text))
        words = [tuple(w.encode()) for w in counts]
        freq = list(counts.values())
        pairs = Counter()
        index = defaultdict(set)

        def update(i, sign):
            for pair in pairwise(words[i]):
                pairs[pair] += sign * freq[i]
                if sign == 1:
                    index[pair].add(i)
                else:
                    index[pair].discard(i)

        for i in range(len(words)):
            update(i, 1)
        rules = []
        while len(rules) < size - 257 and pairs:
            pair, n = pairs.most_common(1)[0]
            if n < 2:
                break
            for i in sorted(index[pair]):
                update(i, -1)
                words[i] = merge(words[i], pair, 256 + len(rules))
                update(i, 1)
            rules.append(pair)
        return cls(rules)

    @lru_cache(maxsize=65536)
    def encode_piece(self, word):
        ids = tuple(word.encode())
        while len(ids) > 1:
            rank = min(
                (self.ranks.get(p, self.eod) for p in pairwise(ids)), default=self.eod
            )
            if rank == self.eod:
                break
            ids = merge(ids, self.rules[rank - 256], rank)
        return ids

    @cached_property
    def rules(self):
        return tuple(self.ranks)

    def encode(self, text):
        if self.alphabet is not None:
            return [
                i
                for c in text
                for i in ([self.chars[c]] if c in self.chars else c.encode())
            ]
        return [i for w in pieces.findall(text) for i in self.encode_piece(w)]

    def decode(self, ids):
        return b"".join(
            self.table[i] if i != self.eod else b"<|endoftext|>" for i in ids
        ).decode(errors="replace")

    def save(self, path):
        Path(path).write_text(
            json.dumps(dict(merges=self.rules, alphabet=self.alphabet))
        )

    @classmethod
    def load(cls, path):
        return cls(**json.loads(Path(path).read_text()))
