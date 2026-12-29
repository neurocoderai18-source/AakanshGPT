"""Generate all fixed continuations, preserving raw IDs, scores and decoded strings."""

import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import torch

from src.tokenizer import Tokenizer

from .model import Static
from .train import load, write


def prompts():
    groups = json.loads(Path("v2/prompts.json").read_text())
    return [(kind, prompt) for kind, items in groups.items() for prompt in items]


def diversity(text):
    words = text.casefold().split()
    row = {"words": len(words)}
    for n in (1, 2, 3):
        items = [tuple(words[i : i + n]) for i in range(len(words) - n + 1)]
        row[f"distinct{n}"] = len(set(items)) / max(len(items), 1)
        if n == 3:
            row["repetition"] = 1 - row["distinct3"] if items else 0
    return row


@torch.inference_mode()
def generate(m, tok, limit=64):
    # Group by exact prefix length. Each prompt has its own independent stream of uniforms.
    device = m.token.weight.device
    items = prompts()
    uniforms = torch.rand(
        len(items), limit, generator=torch.Generator().manual_seed(813)
    ).to(device)
    batches = defaultdict(list)
    for i, (_, text) in enumerate(items):
        batches[len(tok.encode(text))].append(i)
    results = []
    for length, indices in batches.items():
        x = torch.tensor([tok.encode(items[i][1]) for i in indices], device=device)
        cache = Static(length + limit)
        draws = uniforms[indices]
        chunks = []
        for step in range(limit):
            z, cache, _ = m(x, cache, last=True)
            values, ids = z[:, 0].float().topk(40)
            probs = (values / 0.8).softmax(-1)
            # Inverse-CDF sampling over the top 40, identical uniform draw per prompt and position.
            rank = (
                (probs.cumsum(-1) < draws[:, step, None])
                .sum(-1, keepdim=True)
                .clamp_max(39)
            )
            x = ids.gather(1, rank)
            if step == 0:
                first = torch.stack((ids[:, :8].float(), probs[:, :8]), -1).tolist()
            chunks.append(x)
        for i, tokens, top in zip(indices, torch.cat(chunks, 1).tolist(), first):
            stopped = tok.eod in tokens
            tokens = tokens[: tokens.index(tok.eod)] if stopped else tokens
            text = tok.decode(tokens)
            category, prompt = items[i]
            results.append(
                dict(
                    index=i,
                    category=category,
                    prompt=prompt,
                    text=text,
                    ids=tokens,
                    top=[[int(j), p] for j, p in top],
                    eod=stopped,
                    **diversity(text),
                )
            )
    return sorted(results, key=lambda r: r["index"])


def summarize(rows):
    freq = Counter(t for r in rows for t in r["ids"])
    n = sum(freq.values())
    return dict(
        **{
            key: sum(r[key] for r in rows) / len(rows)
            for key in (
                "distinct1",
                "distinct2",
                "distinct3",
                "repetition",
                "words",
                "eod",
            )
        },
        token_entropy_bits=-sum(v / n * math.log2(v / n) for v in freq.values()),
        vocab_fraction=len(freq) / 4095,
        mean_ids=n / len(rows),
        lengths=dict(Counter(len(r["ids"]) for r in rows)),
        duplicates=len(rows) - len({r["text"] for r in rows}),
    )


def main():
    tok = Tokenizer.load("results/bpe.json")
    summary = {}
    for name in (
        "scale_nano",
        "scale_small",
        "base_classic_1280",
        "scale_large",
        "long_large",
        "xl",
        "base_classic",
        "base_modern",
        "base_modern_1280",
        "hard",
        "kd",
    ):
        model = load(name)
        rows = generate(model, tok)
        summary[name] = summarize(rows)
        write("samples_" + name, rows)
        print(name, len(rows), flush=True)
        del model
    write("generation", summary)


if __name__ == "__main__":
    main()
