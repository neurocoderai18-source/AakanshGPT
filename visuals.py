"""Recompute plots from saved measurements without loading checkpoints."""

import json
import statistics as stats
import textwrap
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

from src.tokenizer import Tokenizer

navy = "#091324"
panel = "#111f36"
ink = "#e9f3ff"
muted = "#9eb4d1"
blue = "#62baff"
violet = "#b49aff"
mint = "#5ce1c9"
gold = "#ffc476"
colors = [blue, violet, mint, gold]
plt.rcParams.update(
    {
        "figure.facecolor": navy,
        "axes.facecolor": panel,
        "axes.edgecolor": panel,
        "text.color": ink,
        "axes.labelcolor": muted,
        "xtick.color": muted,
        "ytick.color": muted,
        "axes.titlepad": 12,
        "axes.titleweight": "bold",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "font.size": 11,
        "legend.frameon": False,
        "axes.prop_cycle": plt.cycler(color=colors),
        "svg.fonttype": "path",
        "pdf.fonttype": 42,
    }
)


def read(name):
    return json.loads(Path(f"results/{name}.json").read_text())


def sweep():
    rows = []
    for context, heads in [(64, 4), (128, 4), (256, 4), (256, 1), (256, 2), (256, 8)]:
        runs = [
            read(f"c{context}h{heads}s{seed}")["history"][-1] for seed in (42, 71, 113)
        ]
        row = dict(context=context, heads=heads)
        for k in ["valid", "tokens_s", "peak_MiB"]:
            row[k] = stats.mean(r[k] for r in runs)
            row[k + "_sd"] = stats.stdev(r[k] for r in runs)
        rows.append(row)
    Path("results/sweeps.json").write_text(json.dumps(rows, indent=2))
    return rows


def layout(title, n=2, h=4.9):
    f, axes = plt.subplots(1, n, figsize=(12, h), squeeze=False)
    f.subplots_adjust(left=0.085, right=0.965, top=0.72, bottom=0.18, wspace=0.34)
    f.text(0.047, 0.9, title, fontsize=20, weight="bold")
    f.text(
        0.955,
        0.915,
        "AAKANSHGPT   /   LAB",
        color=blue,
        ha="right",
        size=10,
        weight="bold",
    )
    return axes[0]


def save(name):
    for ext in ("png", "svg"):
        plt.savefig(f"figures/{name}.{ext}", dpi=190)
    plt.close()


def bars(ax, labels, values, title, unit, sd=None):
    ax.bar(labels, values, color=colors, width=0.62, yerr=sd, ecolor=ink, capsize=5)
    ax.set(title=title, ylabel=unit)
    ax.grid(axis="y", alpha=0.13)
    ax.set_axisbelow(True)


def heat(ax, values, title, x, y, labels=None, cmap="magma", **kwargs):
    im = ax.imshow(values, cmap=cmap, aspect="auto", **kwargs)
    ax.set(title=title, xlabel=x, ylabel=y)
    if labels:
        ax.set_xticks(range(len(labels)), labels, rotation=60, ha="right", size=8)
        ax.set_yticks(range(len(labels)), labels, size=8)
    plt.colorbar(im, ax=ax, fraction=0.05, pad=0.035)


def banner():
    f = plt.figure(figsize=(14, 4.2))
    f.text(0.045, 0.77, "AAKANSHGPT", size=38, weight="bold")
    f.text(
        0.048,
        0.64,
        "A decoder trained from random weights on a laptop GPU",
        size=17,
        color=muted,
    )
    f.text(0.95, 0.81, "12,318,720", ha="right", size=27, color=mint, weight="bold")
    f.text(0.95, 0.72, "TRAINABLE PARAMETERS", ha="right", size=10, color=mint)
    for j, (title, body) in enumerate(
        [
            ("Byte BPE", "4,096 IDs"),
            ("Embeddings", "256 × 384"),
            ("Causal attention", "6 × 64"),
            ("GELU MLP", "384 → 1,536 → 384"),
            ("Tied readout", "4,096 logits"),
        ]
    ):
        x = 0.045 + 0.19 * j
        c = violet if j in (2, 3) else blue
        f.add_artist(
            FancyBboxPatch(
                (x, 0.255),
                0.154,
                0.205,
                boxstyle="round,pad=.008,rounding_size=.018",
                facecolor=panel,
                edgecolor=c,
                linewidth=1.2,
                transform=f.transFigure,
            )
        )
        f.text(x + 0.077, 0.38, title, ha="center", weight="bold", size=13)
        f.text(x + 0.077, 0.3, body, ha="center", color=c, size=12)
        if j < 4:
            f.text(x + 0.172, 0.335, "→", ha="center", size=16, color=muted)
    f.text(
        0.59,
        0.132,
        "↑   Pre-norm + residuals   ·   repeat 6 times   ↑",
        color=violet,
        ha="center",
        size=12,
    )
    save("architecture")


def plots():
    Path("figures").mkdir(exist_ok=True)
    banner()
    sw = sweep()
    base = read("base")
    hist = base["history"]
    t = Tokenizer.load("results/bpe.json")
    a, b = layout("Where the parameters go")
    bars(
        a,
        ["Token", "Position", "Blocks", "Norm"],
        np.array([4096 * 384, 256 * 384, 6 * (12 * 384**2 + 13 * 384), 768]) / 1e6,
        "Base parameter count",
        "Millions",
    )
    b.hist([len(x) for x in t.table], bins=np.arange(0.5, 21), color=violet)
    b.set(
        title="Vocabulary excluding EOD", xlabel="Bytes per token", ylabel="Token types"
    )
    save("parameters")
    a, b = layout("Building a byte vocabulary")
    lengths = np.array([len(x) for x in t.table[256:]])
    a.scatter(np.arange(1, len(lengths) + 1), lengths, s=5, alpha=0.45)
    a.set(title="BPE merges", xlabel="Merge rank", ylabel="Bytes in new token")
    p = read("pca")
    x, y = np.array(p["xy"]).T
    b.scatter(x, y, s=12, color=mint, alpha=0.65)
    for i in range(5):
        b.annotate(repr(p["labels"][i]), (x[i], y[i]))
    b.set(title="300 frequent token embeddings", xlabel="PC1", ylabel="PC2")
    save("vocab")
    r = read("attention")
    a, b = layout("Position and visibility")
    heat(a, r["positions"], "Learned positions", "Channel", "Position", cmap="coolwarm")
    heat(
        b,
        np.tri(16),
        "Causal mask · 1 permits attention",
        "Key position",
        "Query position",
        cmap="Blues",
    )
    save("mask")
    axes = layout("First block projections", 3)
    for ax, v, title in zip(axes, r["qkv"], ["Query", "Key", "Value"]):
        heat(ax, v, title, "Channel", "Token index", cmap="coolwarm")
    save("projections")
    a, b = layout("Where each token attends", h=6.5)
    plt.subplots_adjust(bottom=0.24, top=0.79, left=0.1)
    for ax, l, h in [(a, 0, 0), (b, 5, 3)]:
        heat(
            ax,
            r["maps"][l][h],
            f"Layer {l + 1}   /   head {h + 1}",
            "Key",
            "Query",
            r["labels"],
            vmin=0,
            vmax=1,
        )
    save("attention")
    for name, title, items in [
        (
            "training",
            "Learning from 102.4 million tokens",
            [
                (["train", "valid"], "Cross-entropy", "Nats per token"),
                (["ppl"], "Validation perplexity", "Perplexity"),
            ],
        ),
        (
            "schedule",
            "Optimization and resource use",
            [
                (["lr"], "AdamW step size", "Learning rate"),
                (["peak_MiB"], "Peak tensor allocation", "MiB"),
            ],
        ),
    ]:
        axes = layout(title)
        for ax, (keys, label, unit) in zip(axes, items):
            for k in keys:
                ax.plot(
                    [s["tokens"] / 1e6 for s in hist],
                    [s[k] for s in hist],
                    lw=2.5,
                    label=k,
                )
            ax.set(title=label, xlabel="Training tokens (millions)", ylabel=unit)
            ax.legend()
            ax.grid(alpha=0.12)
        save(name)
    runs = [read(k) for k in ("nano", "small", "matched", "large")]
    rows = [s["history"][-1] for s in runs]
    params = [s["params"] / 1e6 for s in runs]
    axes = layout("Equal training budget   /   8.192M tokens", 3)
    for ax, k, title, unit, scale in zip(
        axes,
        ["valid", "tokens_s", "peak_MiB"],
        ["Validation", "Throughput", "Peak allocation"],
        ["Nats/token", "k tokens/s", "MiB"],
        [1, 1000, 1],
    ):
        ax.plot(params, [v[k] / scale for v in rows], marker="o", lw=2)
        ax.set(title=title, xlabel="Parameters (M)", ylabel=unit)
        ax.grid(alpha=0.12)
    save("scale")
    for key, subset in [
        ("context", sw[:3]),
        ("heads", sorted(sw[2:], key=lambda s: s["heads"])),
    ]:
        a, b = layout("Nano   /   mean ± sample SD over three seeds")
        for ax, k, unit in [
            (a, "valid", "Validation loss (nats/token)"),
            (b, "tokens_s", "Training tokens/s"),
        ]:
            ax.errorbar(
                [str(s[key]) for s in subset],
                [s[k] for s in subset],
                yerr=[s[k + "_sd"] for s in subset],
                capsize=6,
                fmt="o-",
                lw=2,
            )
            ax.set(
                xlabel="Context (tokens)" if key == "context" else "Attention heads",
                ylabel=unit,
            )
            ax.grid(alpha=0.12)
        save(key)
    samples = read("sampling")
    a, b = layout("Sampling from the same opening")
    for row in samples[::5]:
        ax = b if row["method"].startswith("Top") else a
        ax.plot(
            np.arange(1, 13),
            [v[1] for v in row["top"]],
            marker=".",
            label=row["method"],
        )
        ax.set(xlabel="Token rank", ylabel="Next-token probability")
        ax.legend()
    save("sampling")
    a, b = layout("Decoding cost   /   batch size one")
    speed = read("speed")
    for sdpa in (False, True):
        for cached in (False, True):
            items = [s for s in speed if s["cache"] == cached and s["sdpa"] == sdpa]
            for ax, k, unit in [
                (a, "tokens_s", "Tokens/s"),
                (b, "decode_ms", "ms/token after first"),
            ]:
                ax.plot(
                    [s["length"] for s in items],
                    [s[k] for s in items],
                    marker="o",
                    label=("SDPA" if sdpa else "Manual") + (" + KV" if cached else ""),
                )
                ax.set(xlabel="Generated tokens", ylabel=unit)
                ax.legend(fontsize=9)
    save("inference")
    a, b = layout("Weight storage   /   FP32 reconstruction")
    comp = read("compression")
    for ax, k, label, scale in [
        (a, "bytes", "Stored file (MB)", 1e6),
        (b, "test_ppl", "Test perplexity", 1),
    ]:
        bars(
            ax,
            ["FP32", "FP16", "INT8", "INT4"],
            [v[k] / scale for v in comp],
            "",
            label,
        )
    save("compression")
    a, b = layout("Overlap and statistical baselines")
    overlap = read("overlap")
    bars(
        a,
        ["G", ".3", ".7", "1", "1.3", "K", "P"],
        [sum(s["matched8"] for s in overlap[j : j + 5]) for j in range(0, 35, 5)],
        "Training overlap by sampler",
        "Sum of matched 8-grams",
    )
    bars(
        b,
        ["Uni", "Bi", "Tri", "Base"],
        [s["test_loss"] for s in read("baselines")] + [read("scores")[2]["loss"]],
        "Held-out BPE loss",
        "Nats per token",
    )
    save("baselines")
    f = plt.figure(figsize=(12, 6))
    f.text(0.045, 0.91, "One prompt across four checkpoints", size=22, weight="bold")
    for j, (step, s) in enumerate(base["samples"].items()):
        y = 0.77 - j * 0.19
        f.text(0.05, y, f"STEP {step}", size=11, color=blue, weight="bold")
        clean = "".join(c if c.isprintable() else " " for c in s)
        f.text(0.2, y, textwrap.fill(clean[:195], 88) + "…", size=12, va="top")
    save("evolution")


if __name__ == "__main__":
    plots()
