"""Search only the fixed queries against the entire training split, one story at a time."""

from collections import Counter, defaultdict

import numpy as np

from src.tokenizer import Tokenizer

from .train import read, write


def grams(words, k):
    return {tuple(words[i : i + k]) for i in range(len(words) - k + 1)}


def analyze(rows, corpus):
    # Invert the smaller side of the comparison. No raw story is saved.
    index = defaultdict(set)
    positions = defaultdict(list)
    literals = [
        (i, r["text"], r["prompt"] + r["text"]) for i, r in enumerate(rows) if r["text"]
    ]
    snippets = []
    for i, r in enumerate(rows):
        words = r["text"].casefold().split()
        snippet = {
            "words": words,
            "tri": grams(words, 3),
            "eight": grams(words, 8),
            "hits": set(),
            "exact": False,
            "boundary": False,
            "best": 0.0,
            "longest": 0,
        }
        snippets.append(snippet)
        for g in snippet["tri"]:
            index[g].add(i)
        for j in range(len(words) - 2):
            positions[tuple(words[j : j + 3])].append((i, j))
    for doc in corpus:
        for i, raw, full in literals:
            if raw in doc:
                snippets[i]["exact"] = True
                if full in doc:
                    snippets[i]["boundary"] = True
        words = doc.casefold().split()
        tri = grams(words, 3)
        counts = Counter(i for g in tri for i in index.get(g, ()))
        for i, shared in counts.items():
            item = snippets[i]
            item["best"] = max(
                item["best"], shared / (len(item["tri"]) + len(tri) - shared)
            )
        for j in range(len(words) - 2):
            for i, q in positions.get(tuple(words[j : j + 3]), ()):
                item = snippets[i]
                text = item["words"]
                if j and q and words[j - 1] == text[q - 1]:
                    continue
                # Only extend the left edge of a maximal match.
                k = 3
                while (
                    j + k < len(words)
                    and q + k < len(text)
                    and words[j + k] == text[q + k]
                ):
                    k += 1
                if k >= 8:
                    item["hits"].update(grams(text[q : q + k], 8))
                item["longest"] = max(item["longest"], k)
    return [
        dict(
            index=r["index"],
            category=r["category"],
            substring=s["exact"],
            prompt_plus_completion=s["boundary"],
            unique8=len(s["eight"]),
            matched8=len(s["hits"]),
            max_trigram_jaccard=s["best"],
            longest_at_least_3=s["longest"],
        )
        for r, s in zip(rows, snippets)
    ]


def stories():
    tok = Tokenizer.load("results/bpe.json")
    train = np.memmap("data/bpe.train.bin", mode="r", dtype="<u2")
    start = 0
    for end in np.flatnonzero(train == tok.eod):
        yield tok.decode(train[start:end])
        start = end + 1


def main():
    names = list(read("generation"))
    groups = [read("samples_" + name) for name in names]
    rows = sum(groups, [])
    result = analyze(rows, stories())
    n = len(groups[0])
    write(
        "overlap", {name: result[i * n : (i + 1) * n] for i, name in enumerate(names)}
    )


if __name__ == "__main__":
    main()
