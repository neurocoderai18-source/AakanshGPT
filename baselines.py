"""Additive-smoothed count models, evaluated at the same window resets as GPT."""

import json
from pathlib import Path

import numpy as np

V = 4096


def lookup(keys, query):
    # Binary searches avoid a dense V**3 table.
    keys.sort()
    return np.searchsorted(keys, query, "right") - np.searchsorted(keys, query, "left")


def run():
    train = np.memmap("data/bpe.train.bin", dtype="<u2", mode="r").astype(np.int64)
    rows = []
    for order in (1, 2, 3):
        scores = {}
        for split in ("valid", "test"):
            ids = np.memmap(f"data/bpe.{split}.bin", dtype="<u2", mode="r")[
                :131073
            ].astype(np.int64)
            windows = np.lib.stride_tricks.sliding_window_view(ids, 257)[::256]
            x, y = windows[:, :-1], windows[:, 1:]
            denom, counts = len(train), np.bincount(train, minlength=V)[y]
            prob = (counts + 0.01) / (denom + 0.01 * V)
            if order > 1:
                prefix = train[:-1].copy()
                hits = lookup(prefix.copy(), x)
                prob = (lookup(prefix * V + train[1:], x * V + y) + 0.01) / (
                    hits + 0.01 * V
                )
            if order > 2:
                prefix = train[:-2] * V + train[1:-1]
                q = x[:, :-1] * V + x[:, 1:]
                hits = lookup(prefix.copy(), q)
                prob[:, 1:] = (
                    lookup(prefix * V + train[2:], q * V + y[:, 1:]) + 0.01
                ) / (hits + 0.01 * V)
            scores[split] = prob
        # Choose smoothing using validation only in follow-up studies.
        rows.append(
            dict(
                order=order,
                alpha=0.01,
                valid_loss=float(-np.log(scores["valid"]).mean()),
                test_loss=float(-np.log(scores["test"]).mean()),
                test_ppl=float(np.exp(-np.log(scores["test"]).mean())),
            )
        )
    Path("results/baselines.json").write_text(json.dumps(rows, indent=2))


if __name__ == "__main__":
    run()
