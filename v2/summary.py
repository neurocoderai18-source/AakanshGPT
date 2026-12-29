"""Collect run-level statistics and measure short generation for ablations and students."""

from statistics import mean, stdev

import torch

from .cache import measure, prefix
from .model import VARIANTS
from .train import CK, OUT, load, read, write


def orders():
    sets = [
        ["base_classic", "base_modern", "scale_nano", "scale_small", "scale_large"],
        ["pilot_classic", "pilot_modern"],
        ["hard", "kd"],
    ]
    sets.extend(
        [[f"ab_{v}_{s}" for v in VARIANTS] + [f"fixed_gqa_{s}"] for s in (42, 71, 113)]
    )
    for names in sets:
        assert len({read(n)["order_sha256"] for n in names}) == 1, names
    return sets


def aggregate(all_rows):
    table = []
    baseline = [all_rows[f"ab_classic_{s}"]["valid"] for s in (42, 71, 113)]
    for v in VARIANTS:
        sample = [all_rows[f"ab_{v}_{s}"] for s in (42, 71, 113)]
        gaps = [r["valid"] - base for r, base in zip(sample, baseline)]
        row = dict(
            variant=v,
            params=sample[0]["params"],
            delta=mean(gaps),
            delta_sd=stdev(gaps),
            paired=gaps,
        )
        for k in (
            "train",
            "valid",
            "test_ppl",
            "tokens_s",
            "peak_mib",
            "generation_tps",
            "seconds",
        ):
            values = [r[k] for r in sample]
            row[k] = mean(values)
            row[k + "_sd"] = stdev(values)
        table.append(row)
    return table


@torch.inference_mode()
def anatomy():
    from src.tokenizer import Tokenizer

    tok = Tokenizer.load("results/bpe.json")
    text = "The little fox ran home because it was afraid of the rain."
    ids = tok.encode(text)
    views = {"text": text, "labels": [tok.decode([i]) for i in ids]}
    for name in ("base_classic", "base_modern"):
        m = load(name, "cpu")
        z, _, maps = m(torch.tensor([ids]), fast=False)
        probs, indices = z.softmax(-1)[0].topk(8)
        views[name] = dict(
            maps=torch.stack(maps)[:, 0].tolist(),
            probs=probs.tolist(),
            ids=indices.tolist(),
        )
    write("anatomy", views)


def main():
    torch.set_num_threads(3)
    groups = orders()
    quality = read("quality")
    generation = {}
    reports = {}
    for name in quality:
        r = read(name)
        final = dict(r["history"][-1])
        final["peak_mib"] = max(h["peak_mib"] for h in r["history"])
        reports[name] = dict(
            **final,
            params=r["params"],
            selected_step=r["best"],
            test_ppl=quality[name]["ppl"],
            file_bytes=(CK / f"{name}.pt").stat().st_size,
            approx_flops=6 * r["params"] * final["tokens"],
        )
        if name.startswith("ab_") or name in (
            "hard",
            "kd",
            "base_modern",
            "base_classic",
        ):
            m = load(name)
            timing = measure(m, prefix(1, 64), "static", steps=16, repeats=3)
            generation[name] = timing
            reports[name]["generation_tps"] = timing["tokens_s"]
            del m
    write("short_decode", generation)
    write("runs", reports)
    write("ablation", aggregate(reports))
    scaling = []
    for name in groups[0]:
        record = read(name)
        for point in record["history"]:
            if point["step"] in (128, 640, 1280, 3200, 6400, 12288):
                scaling.append(
                    dict(
                        name=name,
                        params=record["params"],
                        approx_flops=6 * record["params"] * point["tokens"],
                        **point,
                    )
                )
    write("scaling", scaling)
    logs = []
    for p in sorted(OUT.glob("*.json")):
        d = read(p.stem)
        if isinstance(d, dict) and "order_sha256" in d:
            last = dict(d["history"][-1])
            last["peak_mib"] = max(h["peak_mib"] for h in d["history"])
            logs.append(dict(name=p.stem, params=d["params"], **last))
    anatomy()
    write(
        "totals",
        dict(
            runs=len(logs),
            tokens=sum(r["tokens"] for r in logs),
            seconds=sum(r["seconds"] for r in logs),
            peak_mib=max(r["peak_mib"] for r in logs),
            paired_orders=groups,
            details=logs,
        ),
    )


if __name__ == "__main__":
    main()
