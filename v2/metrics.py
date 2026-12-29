"""Document-level language modeling and paired bootstrap. No test-based selection."""

import math

import numpy as np
import torch
from torch.nn import functional as F

from .corpus import ROOT, digest
from .model import VARIANTS
from .train import DEVICE, load, read, write


def documents(split, limit=None):
    path = ROOT / f"{split}.bin"
    assert digest(path) == read("corpus")[split]["sha256"]
    a = np.memmap(path, mode="r", dtype="<u2")
    docs = []
    start = 0
    for pos in np.flatnonzero(a == 4095):
        docs.append(torch.tensor(a[start:pos].astype(np.int64)))
        start = pos + 1
        if len(docs) == limit:
            break
    return docs


def batches(docs, context, budget=4096, eod=4095):
    # Prefix at chunk start is exactly the preceding token or EOD at document start.
    spans = []
    for i, doc in enumerate(docs):
        tokens = torch.cat([torch.tensor([eod]), doc])
        for start in range(0, len(doc), context):
            spans.append((i, tokens[start : start + context + 1]))
    spans.sort(key=lambda p: len(p[1]))
    size = max(1, budget // context)
    for j in range(0, len(spans), size):
        block = spans[j : j + size]
        batch = torch.nn.utils.rnn.pad_sequence(
            [x for _, x in block], batch_first=True, padding_value=-1
        )
        yield [i for i, _ in block], batch[:, :-1].clamp_min(0), batch[:, 1:]


def summarize(total, byte_count=None):
    nll, n, one, five = total
    loss = float(nll / n)
    return dict(
        n=int(n),
        loss=loss,
        ppl=math.exp(loss),
        top1=float(one / n),
        top5=float(five / n),
        bpb=float(nll / math.log(2) / byte_count) if byte_count else None,
    )


@torch.inference_mode()
def score(m, docs, byte_count=None, context=None):
    device = m.token.weight.device
    totals = torch.zeros((len(docs), 4), dtype=torch.float64)
    predictions = []
    for indices, x, y in batches(docs, context or m.c.context):
        y = y.to(device)
        z = m(x.to(device))[0].float()
        valid = y != -1
        nll = F.cross_entropy(z.transpose(1, 2), y, ignore_index=-1, reduction="none")
        top = z.topk(5, -1).indices
        correct = top == y.unsqueeze(-1)
        values = torch.stack(
            (nll.sum(1), valid.sum(1), correct[:, :, 0].sum(1), correct.any(2).sum(1)),
            1,
        )
        totals.index_add_(0, torch.tensor(indices), values.double().cpu())
        predictions.append(top[:, :, 0][valid].cpu())
    assert totals[:, 1].sum() == sum(map(len, docs))
    return (
        summarize(totals.sum(0).tolist(), byte_count),
        totals[:, :2].numpy(),
        torch.cat(predictions),
    )


def bootstrap(a, b, trials=5000, seed=772):
    """b minus a, length-weighted. Draw the same document indices in both arms."""
    if not np.array_equal(a[:, 1], b[:, 1]):
        raise ValueError("Unpaired targets")
    rng = np.random.default_rng(seed)
    delta = b[:, 0] - a[:, 0]
    lengths = a[:, 1]
    draws = []
    for start in range(0, trials, 200):
        ids = rng.integers(len(a), size=(min(200, trials - start), len(a)))
        draws.extend(delta[ids].sum(1) / lengths[ids].sum(1))
    gap = float(delta.sum() / lengths.sum())
    return dict(
        documents=len(a),
        resamples=trials,
        seed=seed,
        loss_delta=gap,
        ci95=np.percentile(draws, [2.5, 97.5]).tolist(),
        ppl_ratio=math.exp(gap),
        fraction_lower=float(np.mean(delta < 0)),
    )


def suites():
    return (
        [
            "base_classic",
            "base_modern",
            "scale_nano",
            "scale_small",
            "scale_large",
            "long_large",
            "xl",
            "hard",
            "kd",
        ]
        + [f"fixed_ctx_{t}" for t in (128, 512, 1024)]
        + [f"fixed_gqa_{s}" for s in (42, 71, 113)]
        + [f"ctx_{t}" for t in (128, 256, 512, 1024)]
        + [f"ab_{v}_{s}" for v in VARIANTS for s in (42, 71, 113)]
    )


def main():
    docs = documents("final")
    nbytes = read("corpus")["final"]["utf8"]
    scores = {}
    details = {}
    preds = {}
    for name in suites():
        model = load(name)
        row, values, pred = score(model, docs, nbytes)
        run = read(name)
        checkpoint = next(h for h in run["history"] if h["step"] == run["best"])
        scores[name] = dict(
            **row, params=run["params"], selected_tokens=checkpoint["tokens"]
        )
        if name in ("base_classic", "base_modern", "hard", "kd"):
            details[name] = values
            preds[name] = pred
        print(name, round(row["ppl"], 3), flush=True)
        del model
    write("quality", scores)
    write(
        "paired",
        dict(
            modern_minus_classic=bootstrap(
                details["base_classic"], details["base_modern"]
            ),
            kd_minus_hard=bootstrap(details["hard"], details["kd"]),
            teacher_agreement={
                k: (preds[k] == preds["base_modern"]).float().mean().item()
                for k in ("hard", "kd")
            },
        ),
    )
    write("document_losses", {k: v.tolist() for k, v in details.items()})
    from src.generation import load as v1

    comparison = {}
    for name in ("base", "base_classic", "base_modern"):
        model = v1("base", DEVICE) if name == "base" else load(name)
        comparison[name] = {}
        for split in ("legacy_screened", "final"):
            # V1 exposes the same forward signature but defaults to manual attention.
            comparison[name][split] = score(
                model, documents(split), read("corpus")[split]["utf8"]
            )[0]
        del model
    write("bridge", comparison)


if __name__ == "__main__":
    main()
