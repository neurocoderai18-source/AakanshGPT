"""Two different probes: packed-story suffix prediction and zero-shot association."""

import random

import numpy as np
import torch
from torch.nn import functional as F

from src.tokenizer import Tokenizer

from .cache import measure
from .cache import prefix as benchmark_prefix
from .corpus import ROOT
from .train import DEVICE, load, read, write


def retrieval_data(tok, count=256):
    keys = ["dog", "cat", "bird", "fish"]
    colors = ["red", "green", "yellow", "blue"]
    ids = [tok.encode(" " + c) for c in colors]
    assert all(len(v) == 1 for v in ids)
    rng = random.Random(936)
    trials = []
    for i in range(count):
        # Query keys and correct labels are balanced. The test strings never enter fitting.
        key = i % 4
        target = (i // 4) % 4
        others = [j for j in range(4) if j != target]
        rng.shuffle(others)
        values = others[:key] + [target] + others[key:]
        facts = [f"The {k} is {colors[v]}." for k, v in zip(keys, values)]
        rng.shuffle(facts)
        statement = tok.encode(" ".join(facts))
        query = tok.encode(f" The {keys[key]} is")
        trials.append((statement, query, target))
    return [v[0] for v in ids], trials


def make_queries(trials, length, filler):
    rows = []
    for i, (prefix, query, target) in enumerate(trials):
        gap = length - len(prefix) - len(query)
        if gap < 0:
            raise ValueError("Association does not fit")
        start = i * 137
        rows.append(prefix + filler[start : start + gap] + query)
    return torch.tensor(rows), torch.tensor([t[2] for t in trials])


@torch.inference_mode()
def retrieval(m, x, y, colors):
    pred = []
    for batch in x.split(8):
        pred.append(m(batch.to(DEVICE), last=True)[0][:, 0, colors].float().cpu())
    z = torch.cat(pred)
    return dict(
        accuracy=(z.argmax(1) == y).float().mean().item(),
        loss=F.cross_entropy(z, y).item(),
        trials=len(y),
        predictions=z.argmax(1).tolist(),
    )


@torch.inference_mode()
def main():
    tok = Tokenizer.load("results/bpe.json")
    colors, trials = retrieval_data(tok)
    filler = np.memmap(ROOT / "dev.bin", mode="r", dtype="<u2").tolist()
    stream = torch.tensor(
        np.memmap(ROOT / "final.bin", mode="r", dtype="<u2").astype(np.int64)
    )
    windows = stream.unfold(0, 1025, 1024)[:128]
    rows = []
    for length, fixed in [(t, f) for f in (False, True) for t in (128, 256, 512, 1024)]:
        name = ("fixed_" if fixed and length != 256 else "") + f"ctx_{length}"
        model = load(name)
        x, y = make_queries(trials, length, filler)
        long = retrieval(model, x, y, colors)
        short = retrieval(model, *make_queries(trials, 64, filler), colors)
        losses = []
        for batch in windows.split(4):
            ids = batch[:, -length - 1 :].to(DEVICE)
            z = model(ids[:, :-1])[0][:, -64:]
            losses.append(
                F.cross_entropy(z.transpose(1, 2), ids[:, -64:], reduction="none")
                .mean(1)
                .cpu()
            )
        c = model.c
        row = dict(
            context=length,
            run=name,
            **read(name)["history"][-1],
            attention_scores=c.layers * c.heads * length**2,
            kv_bytes=2 * c.layers * c.kv * c.dim * length * 4,
            suffix_nll=torch.cat(losses).mean().item(),
            long=long,
            short=short,
        )
        rows.append(row)
        del model
    timings = []
    for row in rows[4:]:
        model = load(row["run"])
        for bs in (1, 4):
            ids = benchmark_prefix(bs, row["context"])
            for mode in ("full", "dynamic", "static"):
                timings.append(dict(model=row["run"], **measure(model, ids, mode)))
        del model
    write("context_timings", timings)
    write("fixed_context", rows[4:])
    write("long_context", rows[:4])


if __name__ == "__main__":
    main()
