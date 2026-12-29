"""Secondary comparisons fixed independently of generated sample quality."""

import torch

from prepare import source, split
from src.tokenizer import Tokenizer

from .metrics import documents, score
from .train import load, read, write


def main():
    torch.set_num_threads(3)
    tok = Tokenizer.load("results/bpe.json")
    texts = split(source("shakespeare"))["test"]
    out = [torch.tensor(tok.encode(t)) for t in texts]
    size = sum(len(t.encode()) for t in texts)
    stories = documents("final")
    rows = {}
    for name in (
        "scale_nano",
        "scale_small",
        "base_classic_1280",
        "base_modern_1280",
        "scale_large",
        "base_classic",
        "base_modern",
        "long_large",
    ):
        m = load(name)
        rows[name] = dict(
            stories=score(m, stories, read("corpus")["final"]["utf8"])[0],
            drama=score(m, out, size)[0],
        )
        del m
    write("domain", dict(drama_documents=len(texts), drama_bytes=size, models=rows))


if __name__ == "__main__":
    main()
