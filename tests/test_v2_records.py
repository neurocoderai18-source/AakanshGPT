"""Validate released evidence directly, without data files, weights or CUDA."""

import json
import math
from pathlib import Path
from statistics import mean, median, stdev

import pytest

from src.tokenizer import Tokenizer


def read(name):
    return json.loads(Path(f"v2/results/{name}.json").read_text())


def test_paired_evidence():
    docs = read("document_losses")
    for a, b, field in [
        ("base_classic", "base_modern", "modern_minus_classic"),
        ("hard", "kd", "kd_minus_hard"),
    ]:
        x, y = docs[a], docs[b]
        row = read("paired")[field]
        assert len(x) == len(y) == row["documents"] == read("corpus")["final"]["docs"]
        assert all(i[1] == j[1] > 0 for i, j in zip(x, y))
        n = sum(t[1] for t in x)
        assert n == read("corpus")["final"]["positions"] - len(x)
        gap = sum(j[0] - i[0] for i, j in zip(x, y)) / n
        assert gap == pytest.approx(row["loss_delta"])
        assert math.exp(gap) == pytest.approx(row["ppl_ratio"])
        for name in (a, b):
            assert math.exp(sum(t[0] for t in docs[name]) / n) == pytest.approx(
                read("quality")[name]["ppl"]
            )


def test_recorded_timings():
    for trace in read("launch"):
        for method in ("eager", "graph"):
            times = trace["trials_ms"][method]
            assert len(times) == 10
            assert trace[method + "_tps"] == pytest.approx(
                1000 * trace["steps"] / median(times)
            )
        assert trace["agreement"] == 1
    for row in read("cache") + read("context_timings"):
        times = [sum(t["decode"]) for t in row["trials"]]
        assert len(times) == 5
        assert row["tokens_s"] == pytest.approx(
            1000 * row["steps"] * row["batch"] / median(times)
        )
        assert row["max_abs"] < 0.001
        if row["mode"] == "full":
            assert row["kv_bytes"] == 0
        else:
            c = read("base_classic" if row["model"] == "v1" else row["model"])["config"]
            length = c["context"] if row["mode"] == "static" else row["length"]
            assert (
                row["kv_bytes"]
                == 8
                * row["batch"]
                * c["layers"]
                * c["kv"]
                * length
                * c["width"]
                // c["heads"]
            )


def test_ablation_records():
    for row in read("ablation"):
        differences = []
        for seed in [42, 71, 113]:
            base = read(f"ab_classic_{seed}")
            new = read(f"ab_{row['variant']}_{seed}")
            assert new["order_sha256"] == base["order_sha256"]
            assert (
                new["history"][-1]["tokens"] == base["history"][-1]["tokens"] == 2097152
            )
            differences.append(
                new["history"][-1]["valid"] - base["history"][-1]["valid"]
            )
        assert mean(differences) == pytest.approx(row["delta"])
        assert stdev(differences) == pytest.approx(row["delta_sd"])


def test_generation_records():
    tok = Tokenizer.load("results/bpe.json")
    suite = [
        (k, p)
        for k, ps in json.loads(Path("v2/prompts.json").read_text()).items()
        for p in ps
    ]
    for name, stats in read("generation").items():
        rows = read("samples_" + name)
        assert [(r["category"], r["prompt"]) for r in rows] == suite
        assert all(
            tok.decode(r["ids"]) == r["text"] and len(r["ids"]) <= 64 for r in rows
        )
        assert sum(stats["lengths"].values()) == len(rows)
        assert len(rows) == len(read("overlap")[name])


def test_architecture_comparison():
    a, b = map(read, ("base_classic", "base_modern"))
    assert a["order_sha256"] == b["order_sha256"]
    assert a["batch"] == b["batch"] == 8192
    assert a["steps"] == b["steps"] == 12288
    assert abs(a["params"] / b["params"] - 1) < 0.02
    assert [(r["tokens"], r["lr"]) for r in a["history"]] == [
        (r["tokens"], r["lr"]) for r in b["history"]
    ]
    assert a["history"][-1]["tokens"] == b["history"][-1]["tokens"] == 100663296
