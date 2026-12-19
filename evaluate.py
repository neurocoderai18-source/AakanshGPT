"""Run after training. All comparisons use best-validation checkpoints."""

import json
import math
import statistics
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from src.generation import distribution, load, stream
from src.quantization import pack, unpack
from src.tokenizer import Tokenizer
from train import data

device = "cuda" if torch.cuda.is_available() else "cpu"
prompt = "Once upon a time"


def write(name, obj):
    Path(f"results/{name}.json").write_text(json.dumps(obj, indent=2))


def sync():
    if device == "cuda":
        torch.cuda.synchronize()
    return time.perf_counter()


def reset():
    if device == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()


def peak():
    return torch.cuda.max_memory_allocated() / 2**20 if device == "cuda" else None


@torch.inference_mode()
def score(m, ids, n=131072):
    t = m.c.context
    windows = ids[: n + 1].unfold(0, t + 1, t)
    losses, pred = [], []
    for batch in windows.split(16):
        z = m(batch[:, :-1], fast=True)[0].float()
        ce = F.cross_entropy(z.transpose(1, 2), batch[:, 1:].long(), reduction="none")
        losses.append(ce.mean(1).cpu())
        pred.append(z.argmax(-1).cpu())
    a = torch.cat(losses).double()
    return dict(
        loss=a.mean().item(),
        ppl=math.exp(a.mean().item()),
        window_se=a.std().item() / len(a) ** 0.5,
        n=len(a) * t,
    ), torch.cat(pred)


@torch.inference_mode()
def bench(m, length, cached, fast, reps=3):
    # Fixed 16-token prefix, greedy GPU decode, no host sampling or EOD break.
    ids = data("bpe", "valid", device)[:16].unsqueeze(0).long().clone()

    def once(n):
        cache = None
        x = ids
        start = sync()
        for i in range(n):
            inp = x[:, -1:] if cache is not None else x
            z, state, _ = m(inp, cache, fast, last=True)
            cache = state if cached else None
            x = torch.cat([x, z[:, -1].argmax(-1, keepdim=True)], 1)
            if i == 0:
                first = sync() - start
        return first, sync() - start

    once(12)
    reset()
    times = [once(length) for _ in range(reps)]
    first, total = map(statistics.median, zip(*times))
    return dict(
        length=length,
        cache=cached,
        sdpa=fast,
        first_ms=first * 1000,
        decode_ms=1000 * statistics.median(b - a for a, b in times) / (length - 1),
        seconds=total,
        tokens_s=length / total,
        peak_MiB=peak(),
        trials=times,
    )


def generation(m, tok):
    return prompt + "".join(stream(m, tok, prompt, limit=80))


@torch.inference_mode()
def compression(tok):
    base = load()
    rows = []
    for bits in (32, 16, 8, 4):
        obj = pack(base.state_dict(), bits)
        path = Path(f"checkpoints/weights{bits}.pt")
        torch.save(obj, path)
        model = load()
        model.load_state_dict(
            unpack(torch.load(path, weights_only=True, map_location="cpu"))
        )
        model.to(device)
        val, _ = score(model, data("bpe", "valid", device))
        test, pred = score(model, data("bpe", "test", device))
        if bits == 32:
            ref = pred
            original = path.stat().st_size
        speed = bench(model, 96, True, True)
        rows.append(
            dict(
                bits=bits,
                bytes=path.stat().st_size,
                ratio=original / path.stat().st_size,
                valid=val["loss"],
                test_ppl=test["ppl"],
                agreement=(pred == ref).float().mean().item(),
                sample=generation(model, tok),
                **speed,
            )
        )
        del model
    write("compression", rows)


@torch.inference_mode()
def sampling(m, tok):
    settings = {
        "Greedy": dict(temperature=0),
        **{f"T {t}": dict(temperature=t) for t in (0.3, 0.7, 1.0, 1.3)},
        "Top K": dict(k=10),
        "Top P": dict(p=0.90),
    }
    logits = m(torch.tensor([tok.encode(prompt)], device=device), fast=True)[0][0, -1]
    samples = []
    for label, options in settings.items():
        args = {"temperature": 1.0, "k": 0, "p": 1.0} | options
        dist = distribution(logits, [], **args)
        values, ids = dist.topk(12)
        for seed in (42, 71, 113, 202, 333):
            text = "".join(stream(m, tok, prompt, limit=96, seed=seed, **args))
            words = text.lower().split()
            grams = list(zip(words, words[1:], words[2:]))
            samples.append(
                dict(
                    method=label,
                    seed=seed,
                    text=text,
                    words=len(words),
                    distinct1=len(set(words)) / max(len(words), 1),
                    repeat3=1 - len(set(grams)) / len(grams) if grams else 0,
                    top=[
                        [tok.decode([i]), v]
                        for i, v in zip(ids.tolist(), values.tolist())
                    ],
                )
            )
    write("sampling", samples)
    return samples


def overlap(samples, tok):
    # Case-folded whitespace words, punctuation retained. No cross-story matches.
    def grams(s):
        words = s.casefold().split()
        return {tuple(words[i : i + 8]) for i in range(len(words) - 7)}

    queries = [grams(s["text"]) for s in samples]
    want = set.union(*queries)
    hits = set()
    exact = set()
    texts = {s["text"].strip() for s in samples}
    train = np.memmap("data/bpe.train.bin", mode="r", dtype="<u2")
    start = 0
    for end in np.flatnonzero(train == tok.eod):
        doc = tok.decode(train[start:end])
        if doc in texts:
            exact.add(doc)
        hits.update(grams(doc) & want)
        start = end + 1
    write(
        "overlap",
        [
            dict(
                method=s["method"],
                seed=s["seed"],
                exact=s["text"].strip() in exact,
                unique8=len(q),
                matched8=len(q & hits),
            )
            for s, q in zip(samples, queries)
        ],
    )


@torch.inference_mode()
def inspect_model(m, tok):
    text = "The little fox ran home because it was afraid of the rain."
    ids = tok.encode(text)
    x = torch.tensor([ids], device=device)
    logits, _, maps = m(x)
    fast = m(x, fast=True)[0]
    past = None
    seq = []
    for piece in x.split(1, 1):
        y, past, _ = m(piece, past, fast=True)
        seq.append(y)
    err = (torch.cat(seq, 1) - logits).abs().max().item()
    assert err < 1e-4
    block = m.blocks[0]
    qkv = block.attn.qkv(
        block.first(m.token(x) + m.pos(torch.arange(len(ids), device=device)))
    )
    write(
        "attention",
        dict(
            text=text,
            labels=[tok.decode([i]) for i in ids],
            cached_max_error=err,
            sdpa_max_error=(logits - fast).abs().max().item(),
            maps=torch.stack(maps)[:, 0].cpu().tolist(),
            qkv=[a[0, :, :24].tolist() for a in qkv.chunk(3, -1)],
            positions=m.pos.weight[:64, :64].tolist(),
        ),
    )
    # PCA on the most common 300 training token vectors.
    common = np.argsort(
        -np.bincount(np.memmap("data/bpe.train.bin", mode="r", dtype="<u2"))
    )[:300]
    vectors = m.token.weight.cpu()[common]
    centered = vectors - vectors.mean(0)
    _, _, v = torch.linalg.svd(centered, full_matrices=False)
    write(
        "pca",
        dict(
            labels=[tok.decode([i]) for i in common], xy=(centered @ v[:2].T).tolist()
        ),
    )


@torch.inference_mode()
def compare_tokens():
    rows = []
    for tag, name in [("bpe", "nano"), ("char", "char")]:
        t = Tokenizer.load(f"data/{tag}.json")
        ids = data(tag, "test", device)
        end = int((ids == t.eod).nonzero()[199].item()) + 1
        docs = t.decode(ids[:end].tolist()).split("<|endoftext|>")[:-1]
        text = "\n".join(docs)
        times = []
        for _ in range(6):
            a = time.perf_counter()
            seq = t.encode(text)
            b = time.perf_counter()
            assert t.decode(seq) == text
            times.append((b - a, time.perf_counter() - b))
        enc, dec = map(statistics.median, zip(*times[1:]))
        m = load(name, device)
        bits = 0
        # Start with EOD and score each content byte including first, skip EOD targets.
        inputs = torch.cat((ids.new_tensor([t.eod]), ids[:end]))
        for batch in inputs.unfold(0, 257, 256).split(16):
            z = m(batch[:, :-1], fast=True)[0]
            bits += F.cross_entropy(
                z.transpose(1, 2),
                batch[:, 1:].long(),
                ignore_index=t.eod,
                reduction="sum",
            ).item()
        tail = inputs[(end // 256) * 256 :]
        if len(tail) > 1:
            z = m(tail[:-1][None], fast=True)[0][0]
            bits += F.cross_entropy(
                z, tail[1:].long(), ignore_index=t.eod, reduction="sum"
            ).item()
        rows.append(
            dict(
                tag=tag,
                vocab=t.size,
                seq=len(seq),
                bytes_per_id=len(text.encode()) / len(seq),
                encode_MB_s=len(text.encode()) / 1e6 / enc,
                decode_MB_s=len(text.encode()) / 1e6 / dec,
                bpb=bits / math.log(2) / sum(len(d.encode()) for d in docs),
            )
        )
    write("tokenizers", rows)


def main():
    torch.set_num_threads(4)
    tok = Tokenizer.load("data/bpe.json")
    rows = []
    for name in ("nano", "small", "base", "large", "char", "shakespeare", "matched"):
        m = load(name, device)
        tag = name if name in ("char", "shakespeare") else "bpe"
        test, _ = score(m, data(tag, "test", device))
        rows.append(dict(model=name, **test))
        del m
    write("scores", rows)
    compression(tok)
    m = load("base", device)
    write(
        "speed",
        [
            bench(m, n, c, f)
            for n in (32, 96, 224)
            for f in (False, True)
            for c in (False, True)
        ],
    )
    inspect_model(m, tok)
    compare_tokens()
    samples = sampling(m, tok)
    overlap(samples, tok)


if __name__ == "__main__":
    main()
