"""Paired seed-level effects and verification independent of any accelerator."""

import itertools
import json
import math
from pathlib import Path
from statistics import mean, stdev

ROOT = Path("v2/replication")
OUT = ROOT / "results"
OLD = Path("v2/results")
SEEDS = (42, 71, 113)
PAIRS = [(f"base_classic_{s}", f"base_modern_{s}") for s in SEEDS]
LARGE = ("large_classic", "large_modern")
NAMES = [n for p in PAIRS + [LARGE] for n in p] + ["xl"]
HISTORICAL = {
    "base_classic_42": "base_classic",
    "base_modern_42": "base_modern",
    "large_classic": "long_large",
}


def read(name, root=OUT):
    return json.loads((root / (name + ".json")).read_text(encoding="utf8"))


def write(name, data):
    target = OUT / (name + ".json")
    scratch = target.with_suffix(".tmp")
    scratch.write_text(
        json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf8"
    )
    scratch.replace(target)


def history(name):
    return read(HISTORICAL[name], OLD) if name in HISTORICAL else read(name)


def paired_stats(differences):
    # For df=2, CDF(t)=1/2+t/(2*sqrt(t^2+2)). Invert at p=.975.
    if len(differences) != 3:
        raise ValueError("Protocol requires exactly three independent training pairs")
    critical = math.sqrt(2 * 0.95**2 / (1 - 0.95**2))
    avg, s = mean(differences), stdev(differences)
    margin = critical * s / math.sqrt(3)
    return {
        "n": 3,
        "values": differences,
        "mean": avg,
        "sd": s,
        "t95": [avg - margin, avg + margin],
        "geometric_ppl_ratio": math.exp(avg),
        "lower": sum(d < 0 for d in differences),
    }


def check_order(left, right):
    for key in (
        "size",
        "seed",
        "batch",
        "steps",
        "interval",
        "bf16",
        "teacher",
        "order_sha256",
    ):
        if left[key] != right[key]:
            raise ValueError("Pair mismatch in " + key)
    for key in ("layers", "width", "heads", "context", "vocab", "dropout"):
        if left["config"][key] != right["config"][key]:
            raise ValueError("Mismatched geometry in " + key)
    if [r["variant"] for r in (left, right)] != ["classic", "modern"]:
        raise ValueError("Wrong arm order")

    def milestones(run):
        return [(r["step"], r["tokens"], r["lr"], r["micro"]) for r in run["history"]]

    if milestones(left) != milestones(right):
        raise ValueError("Inconsistent training history")


def validate():
    logs = {n: history(n) for n in NAMES}
    assert read("corpus", OLD) == read("corpus")
    for n, r in logs.items():
        steps = 12288 if n.startswith("base") else 30720
        h = r["history"]
        assert r["steps"] == steps == h[-1]["step"] and r["batch"] == 8192
        assert r["best"] == min(h, key=lambda x: x["valid"])["step"]
        assert all(x["step"] * 8192 == x["tokens"] for x in h)
        assert all(
            x["step"] < y["step"] and x["seconds"] < y["seconds"]
            for x, y in itertools.pairwise(h)
        )
        assert r["bf16"] and r["teacher"] is None
    for a, b in PAIRS + [LARGE]:
        check_order(logs[a], logs[b])
    assert [logs[a]["seed"] for a, b in PAIRS] == list(SEEDS)
    assert len({logs[a]["order_sha256"] for a, b in PAIRS}) == len(SEEDS)
    for i in (0, 1):
        assert all(logs[p[i]]["config"] == logs[PAIRS[0][i]]["config"] for p in PAIRS)
    pilot = read("xl", OLD)
    xl = logs["xl"]
    assert (
        xl["config"] == pilot["config"] and xl["order_sha256"] == pilot["order_sha256"]
    )
    assert xl["history"][: len(pilot["history"])] == pilot["history"]
    assert xl["config"]["context"] == 512 and xl["variant"] == "modern"
    assert all(r["config"]["context"] == 256 for n, r in logs.items() if n != "xl")
    return logs


def ledger(logs):
    rows = {}
    for n, r in logs.items():
        h = r["history"]
        x = h[-1]
        prior = (
            read("xl", OLD)["history"][-1]
            if n == "xl"
            else x
            if n in HISTORICAL
            else {"tokens": 0, "seconds": 0}
        )
        rows[n] = {
            "params": r["params"],
            "seed": r["seed"],
            "step": x["step"],
            "tokens": x["tokens"],
            "selected_step": r["best"],
            "selected_tokens": r["best"] * r["batch"],
            "train": x["train"],
            "dev": x["valid"],
            "best_dev": min(y["valid"] for y in h),
            "seconds": x["seconds"],
            "tokens_s": x["tokens_s"],
            "peak_mib": max(y["peak_mib"] for y in h),
            "added_tokens": x["tokens"] - prior["tokens"],
            "added_seconds": x["seconds"] - prior["seconds"],
            "order_sha256": r["order_sha256"],
        }
    old = read("totals", OLD)
    tokens = sum(r["added_tokens"] for r in rows.values())
    seconds = sum(r["added_seconds"] for r in rows.values())
    return {
        "rows": rows,
        "added_tokens": tokens,
        "added_seconds": seconds,
        "added_fits": 5,
        "continued": 1,
        "cumulative_fits": old["runs"] + 5,
        "cumulative_tokens": old["tokens"] + tokens,
        "cumulative_seconds": old["seconds"] + seconds,
        "peak_mib": max(old["peak_mib"], max(r["peak_mib"] for r in rows.values())),
    }


def aggregate(scores):
    result = {}
    for endpoint in ["terminal", "selected"]:
        result[endpoint] = {}
        for split in ["final", "confirmation"]:
            values = {n: scores[n][endpoint][split] for n in NAMES}
            changes = [values[b]["loss"] - values[a]["loss"] for a, b in PAIRS]
            data = {
                "base": paired_stats(changes),
                "large_delta": values[LARGE[1]]["loss"] - values[LARGE[0]]["loss"],
            }
            for i, k in enumerate(("classic", "modern")):
                data[k] = {}
                for metric in ("ppl", "loss", "top1", "top5", "bpb"):
                    y = [values[p[i]][metric] for p in PAIRS]
                    data[k][metric] = {"mean": mean(y), "sd": stdev(y)}
            result[endpoint][split] = data
    return result
