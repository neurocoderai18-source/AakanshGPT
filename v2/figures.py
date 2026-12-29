"""Rebuild vector and raster plates from saved results. No model or GPU required."""

import json
import math
import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch

from src.tokenizer import Tokenizer

ROOT = Path("v2")
OUT = ROOT / "figures"
OUT.mkdir(exist_ok=True)
BLUE, VIOLET, TEAL, ORANGE, RED = "#1164c6", "#7837cb", "#007b73", "#b65018", "#b3355d"
INK, MUTED, GRID = "#11253e", "#475f79", "#dce6f0"
PALETTE = [BLUE, VIOLET, TEAL, ORANGE, RED]
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 11,
        "axes.labelcolor": INK,
        "text.color": INK,
        "axes.edgecolor": GRID,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "xtick.major.size": 0,
        "ytick.major.size": 0,
        "legend.frameon": False,
        "svg.hashsalt": "agpt2",
        "axes.prop_cycle": plt.cycler(color=PALETTE),
    }
)
PAIR = ["base_classic", "base_modern"]
SCALE = ["scale_nano", "scale_small", "base_classic", "scale_large"]


def read(key):
    return json.loads((ROOT / "results" / (key + ".json")).read_text())


def plate(title, note, columns=1):
    fig, axes = plt.subplots(1, columns, figsize=(10.4, 5.2), squeeze=False)
    fig.subplots_adjust(left=0.11, right=0.965, top=0.755, bottom=0.15, wspace=0.32)
    fig.text(0.047, 0.89, title, weight="bold", fontsize=19)
    fig.text(0.047, 0.815, note, fontsize=11, color=MUTED)
    for ax in axes[0]:
        ax.set_axisbelow(True)
        ax.grid(axis="y", color=GRID, linewidth=0.7)
    return axes[0] if columns > 1 else axes[0, 0]


def save(name):
    fig = plt.gcf()
    path = OUT / (name + ".svg")
    fig.savefig(path, metadata={"Date": None})
    path.write_text(
        "\n".join(l.rstrip() for l in path.read_text(encoding="utf8").splitlines())
        + "\n",
        encoding="utf8",
    )
    fig.savefig(OUT / (name + ".png"), dpi=240)
    plt.close(fig)


def box(ax, x, y, w, h, label, c, bg):
    ax.add_patch(
        FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=.008,rounding_size=.022",
            facecolor=bg,
            edgecolor=c,
            lw=1.3,
        )
    )
    ax.text(
        x + w / 2,
        y + h / 2,
        label,
        ha="center",
        va="center",
        fontsize=11,
        color=c,
        weight="bold",
    )


def diagram():
    f = plt.figure(figsize=(12, 3.9), facecolor="#08172d")
    ax = f.add_axes([0, 0, 1, 1])
    ax.set(xlim=(0, 1), ylim=(0, 1))
    ax.axis("off")
    ax.text(
        0.046,
        0.79,
        "INDEPENDENT RESEARCH     /     V2     •     PYTORCH",
        color="#79cfed",
        weight="bold",
        fontsize=11,
    )
    ax.text(0.04, 0.52, "AakanshGPT", fontsize=46, color="white", weight="bold")
    ax.text(
        0.046, 0.34, "Two decoders. One training order.", color="#d5e5ff", fontsize=17
    )
    ax.text(
        0.046,
        0.15,
        "TinyStories     /     100.66M targets per Base model",
        color="#9fb6d9",
        fontsize=12,
    )
    for k, (name, col, g) in enumerate(
        [("CLASSIC", "#68bfff", 6), ("MODERN", "#c6a4ff", 3)]
    ):
        left = 0.57 + 0.218 * k
        ax.text(
            left + 0.077, 0.8, name, color=col, fontsize=12, ha="center", weight="bold"
        )
        for i in range(6):
            x = left + i * 0.031
            target = left + ((i // (6 // g) + 0.5) * (6 // g) - 0.5) * 0.031
            ax.plot([x, target], [0.64, 0.31], color=col, lw=2)
            ax.scatter(x, 0.64, s=80, color=col, zorder=2)
            ax.scatter(target, 0.31, s=100, marker="s", color=col, zorder=2)
        ax.text(
            left + 0.077,
            0.15,
            f"6 Q   /   {g} KV",
            color="white",
            ha="center",
            fontsize=11,
        )
    save("banner")
    for family, n, c, bg in zip(
        ["Classic", "Modern"], PAIR, PALETTE, ["#eff7ff", "#f6efff"]
    ):
        cfg = read(n)["config"]
        modern = cfg["rope"]
        ax = plate(
            f"{family} Base   /   causal decoder",
            f"{read(n)['params']:,} trainable parameters     •     384 channels     •     256 positions     •     4,096 IDs",
        )
        ax.set(xlim=(0, 1), ylim=(0, 1))
        ax.axis("off")
        ax.set_position([0.04, 0.08, 0.92, 0.685])
        labels = [
            "Token table" if modern else "Token + position",
            "RMSNorm  →  RoPE  →  GQA" if modern else "LayerNorm  →  MHA",
            "RMSNorm  →  SwiGLU" if modern else "LayerNorm  →  GELU",
            "Norm + tied readout",
        ]
        for i, (x, w) in enumerate(
            zip([0.012, 0.24, 0.56, 0.82], [0.17, 0.256, 0.2, 0.165])
        ):
            if i == 3:
                labels[i] = "Norm → logits"
            box(ax, x, 0.41, w, 0.2, labels[i], c, bg)
            if i < 3:
                ax.annotate(
                    "",
                    xy=([0.23, 0.55, 0.81][i], 0.51),
                    xytext=(x + w + 0.008, 0.51),
                    arrowprops=dict(arrowstyle="->", lw=1.7, color=MUTED),
                )
            if i in (1, 2):
                ax.plot(
                    [x - 0.02, x - 0.02, x + w + 0.02, x + w + 0.02],
                    [0.51, 0.78, 0.78, 0.55],
                    color=c,
                    lw=1.5,
                )
                ax.text(x + w / 2, 0.82, "Residual + dropout", ha="center", color=c)
            ax.text(
                x + w / 2,
                0.29,
                [
                    "[B, T, 384]",
                    f"6 queries  /  {cfg['kv']} KV",
                    f"F = {cfg['hidden']:,}",
                    "Tied weights",
                ][i],
                ha="center",
                color=MUTED,
            )
        ax.plot([0.23, 0.23, 0.77, 0.77], [0.19, 0.13, 0.13, 0.19], lw=1.5, color=MUTED)
        ax.text(
            0.5,
            0.018,
            "Repeat the two residual sublayers six times",
            ha="center",
            weight="bold",
        )
        save(family.lower())
    axes = plate(
        "Query routing",
        "Six query heads share different numbers of key and value projections. One column per topology.",
        3,
    )
    for ax, g, kind in zip(axes, [6, 3, 1], ["MHA", "GQA", "MQA"]):
        ax.axis("off")
        for i in range(6):
            t = i // (6 // g)
            end = (t + 0.5) * 6 / g - 0.5
            c = PALETTE[t % 5]
            ax.plot([i, end], [0.8, 0.25], lw=2, color=c)
            ax.scatter([i, end], [0.8, 0.25], color=c, s=90, zorder=3)
            ax.text(i, 0.9, str(i + 1), ha="center")
        ax.set(xlim=(-0.5, 5.5), ylim=(0, 1.2))
        ax.text(2.5, 1.08, kind, ha="center", weight="bold", fontsize=15)
        ax.text(
            2.5,
            0.04,
            f"{g} KV group" + ("s" if g != 1 else ""),
            ha="center",
            color=MUTED,
        )
    save("heads")
    axes = plate(
        "Rotary positions",
        "Unit vector at positions 0 through 6. Slower channel pairs turn through smaller angles.",
        3,
    )
    for j, ax in zip([0, 4, 10], axes):
        angle = np.arange(7) * 10000 ** (-2 * j / 64)
        circ = np.linspace(0, 2 * np.pi, 200)
        ax.plot(np.cos(circ), np.sin(circ), color=GRID)
        for i, a in enumerate(angle):
            ax.plot(
                [0, np.cos(a)],
                [0, np.sin(a)],
                color=VIOLET,
                alpha=0.16 + 0.13 * i,
                marker="o",
                ms=4,
            )
        ax.set(
            aspect="equal",
            xlim=(-1.12, 1.12),
            ylim=(-1.12, 1.12),
            xticks=[-1, 0, 1],
            yticks=[-1, 0, 1],
            xlabel=f"Pair {j}  ·  {angle[1]:.3f} rad / ID",
        )
    save("rope")
    x = np.linspace(-4, 5, 200)
    ax = plate(
        "Centring changes the response",
        "Outputs for the first channel of [1, 2, 3] plus a common offset. Unit gain and zero bias.",
    )
    z = x[:, None] + np.arange(1, 4)
    ax.plot(
        x, (z[:, 0] - z.mean(1)) / np.sqrt(z.var(1) + 1e-5), label="LayerNorm", lw=3
    )
    ax.plot(x, z[:, 0] / np.sqrt((z * z).mean(1) + 1e-5), label="RMSNorm", lw=3)
    ax.set(xlabel="Offset added to all channels", ylabel="First normalized value")
    ax.legend()
    save("norm")
    ax = plate(
        "Pointwise gates",
        "Analytic slice through the feedforward branch before the output projection. V is the value channel.",
    )
    ax.plot(
        x, 0.5 * x * (1 + np.vectorize(math.erf)(x / np.sqrt(2))), lw=2.7, label="GELU"
    )
    for value in (1, -0.5):
        ax.plot(
            x,
            value * x / (1 + np.exp(-x)),
            lw=2.6,
            ls="--",
            label=f"SwiGLU, V = {value}",
        )
    ax.set(xlabel="Gate input", ylabel="Output")
    ax.legend()
    save("gates")


def measured():
    runs = read("runs")
    quality = read("quality")

    def bars(ax, labels, values, ylabel, fmt=".2f"):
        b = ax.bar(labels, values, color=PALETTE, width=0.6)
        ax.bar_label(
            b, labels=[format(v, fmt) for v in values], padding=4, weight="bold"
        )
        ax.set(ylabel=ylabel, ylim=(0, 1.22 * max(values)))

    axes = plate(
        "The Base comparison",
        "Same 100,663,296 positions in the same order. One training seed per architecture.",
        3,
    )
    for ax, d, k, title in zip(
        axes,
        [quality, quality, runs],
        ["ppl", "top1", "seconds"],
        ["Test perplexity", "Top-1 accuracy (%)", "Training minutes"],
    ):
        bars(
            ax,
            ["Classic", "Modern"],
            [
                d[n][k] * (100 if k == "top1" else 1 / 60 if k == "seconds" else 1)
                for n in PAIR
            ],
            title,
        )
    save("comparison")
    for k, title, y, name in [
        ("valid", "Matched learning curves", "Development nats / ID", "learning"),
        ("ppl", "Perplexity during training", "Development perplexity", "perplexity"),
    ]:
        ax = plate(
            title,
            "Base checkpoints at recorded validation steps. The horizontal axis uses logarithmic spacing.",
        )
        for n in PAIR:
            h = read(n)["history"]
            ax.plot(
                [r["tokens"] / 1e6 for r in h],
                [r[k] for r in h],
                ".-",
                lw=2.5,
                ms=7,
                label=n[5:].title(),
            )
        ax.set(xscale="log", xlabel="Processed targets (million)", ylabel=y)
        if k == "ppl":
            ax.set_yscale("log")
        ax.set_xticks(
            [1, 2, 5, 10, 25, 50, 100], ["1", "2", "5", "10", "25", "50", "100"]
        )
        ax.legend()
        save(name)
    rows = read("scaling")
    scale = [
        next(r for r in rows if r["step"] == 1280 and r["name"] == n) for n in SCALE
    ]
    labels = ["Nano", "Small", "Base", "Large"]
    for name, key, title, units, div in [
        (
            "scaling",
            "valid",
            "Scaling Classic at equal exposure",
            "Development nats / ID",
            1,
        ),
        (
            "efficiency",
            "tokens_s",
            "Throughput at the matched milestone",
            "Thousands of targets / s",
            1000,
        ),
        (
            "memory",
            "peak_mib",
            "Training memory by model size",
            "Peak allocation (MiB)",
            1,
        ),
    ]:
        ax = plate(
            title,
            "Classic models after 10,485,760 targets. Same batch size, sequence length and learning rate schedule.",
        )
        bars(
            ax,
            labels,
            [r[key] / div for r in scale],
            units,
            ".3f" if key == "valid" else ",.0f",
        )
        save(name)
    for name, title, key, div, units in [
        (
            "parameters",
            "Quality per parameter budget",
            "params",
            1e6,
            "Trainable parameters (million)",
        ),
        (
            "compute",
            "Quality versus estimated training compute",
            "approx_flops",
            1e12,
            "Estimated TFLOP   •   6 × parameters × targets",
        ),
    ]:
        ax = plate(
            title,
            "Scaling checkpoints. Connecting lines join measurements. The horizontal axis uses log spacing.",
        )
        groups = [128, 640, 1280] if key == "params" else SCALE + PAIR[1:]
        for g in groups:
            points = sorted(
                [
                    r
                    for r in rows
                    if (
                        r["step"] == g and r["name"] in SCALE
                        if key == "params"
                        else r["name"] == g
                    )
                ],
                key=lambda r: r[key],
            )
            label = (
                f"{points[0]['tokens'] / 1e6:.2f}M targets"
                if key == "params"
                else g.replace("scale_", "").replace("_", " ").title()
            )
            ax.plot(
                [r[key] / div for r in points],
                [r["valid"] for r in points],
                "o-",
                lw=2.3,
                label=label,
            )
        ax.set(xscale="log", xlabel=units, ylabel="Development nats / ID")
        ax.legend(fontsize=10)
        save(name)
    ab = read("ablation")
    ax = plate(
        "Only some variants helped early training",
        "Paired development loss change after 2.10M targets. Whiskers show one sample SD over three Nano seeds.",
    )
    ax.set_position([0.22, 0.16, 0.73, 0.59])
    ax.axvline(0, color=MUTED, lw=1.2)
    for i, row in enumerate(ab):
        ax.errorbar(
            row["delta"],
            i,
            xerr=row["delta_sd"],
            fmt="o",
            capsize=5,
            color=BLUE if row["delta"] < 0 else VIOLET,
            lw=2,
            ms=7,
        )
    ax.set_yticks(
        range(8),
        [
            "Classic",
            "RoPE",
            "RMSNorm",
            "SwiGLU",
            "GQA",
            "RoPE + RMS",
            "+ SwiGLU",
            "Modern",
        ],
    )
    ax.invert_yaxis()
    ax.set_xlabel("Change in nats / ID relative to Classic    ← lower is better")
    save("ablation")
    axes = plate(
        "Does a cache pay for itself?",
        "Decode throughput divided by full recomputation. Values above the dashed line favour caching.",
        2,
    )
    for ax, b in zip(axes, [1, 4]):
        ax.axhline(1, color=MUTED, ls="--")
        for row in read("crossover"):
            if row["model"] in PAIR and row["batch"] == b and row["mode"] != "legacy":
                r = row["ratios"]
                ax.plot(
                    list(map(int, r)),
                    list(r.values()),
                    "o",
                    ls="-" if row["mode"] == "dynamic" else ":",
                    color=PALETTE[PAIR.index(row["model"])],
                    label=row["model"][5:].title() + " " + row["mode"],
                    lw=2,
                )
        ax.set(
            xticks=[32, 64, 128, 256],
            xlabel=f"Terminal prefix (IDs)   /   batch {b}",
            ylabel="Speed ratio",
            ylim=(0.81, 1.42),
        )
        ax.legend(loc="upper left", fontsize=9)
    save("cache")
    rows = read("long_context")
    axes = plate(
        "A longer window did not solve retrieval",
        "Modern Nano  •  256 balanced four-choice trials per condition. The dashed line is random choice.",
        2,
    )
    xs = [str(r["context"]) for r in rows]
    if (ROOT / "results/fixed_context.json").exists():
        fixed = read("fixed_context")
        for data, label in [(rows, "Variable width"), (fixed, "Fixed width")]:
            axes[0].plot(xs, [r["suffix_nll"] for r in data], "o-", lw=2.5, label=label)
        axes[0].legend()
    else:
        axes[0].plot(xs, [r["suffix_nll"] for r in rows], "o-", lw=2.5)
    axes[0].set(xlabel="Context (IDs)", ylabel="Suffix loss (nats / ID)")
    axes[1].bar(
        xs, [r["long"]["accuracy"] * 100 for r in rows], color=VIOLET, width=0.5
    )
    axes[1].axhline(25, color=INK, ls="--")
    axes[1].set(
        xlabel="Original sweep context (IDs)", ylabel="Correct (%)", ylim=(0, 45)
    )
    save("context")
    axes = plate(
        "Distilling Modern into Small",
        "One student seed. The interval resamples paired test documents. Timing includes teacher inference.",
        2,
    )
    pair = read("paired")["kd_minus_hard"]
    bars(
        axes[0],
        ["CE only", "Distilled"],
        [runs[n]["seconds"] for n in ("hard", "kd")],
        "Training seconds",
    )
    ax = axes[1]
    ax.axvline(0, color=MUTED, ls="--")
    ax.plot(pair["ci95"], [0.5, 0.5], "|-", color=VIOLET, ms=18, lw=3)
    ax.scatter(pair["loss_delta"], 0.5, c=VIOLET, s=100)
    ax.set(
        xlabel="Change in test nats / ID", yticks=[], ylim=(0, 1), xlim=(-0.006, 0.0015)
    )
    ax.text(
        pair["loss_delta"], 0.62, "95% bootstrap interval", ha="center", weight="bold"
    )
    save("distillation")
    rows = [r for r in read("compression") if r["runtime"] == "fp32"]
    axes = plate(
        "Storage versus predictive quality",
        "Modern Base reconstructed to FP32. The line joins non-dominated files. Right panel shows fine differences.",
        2,
    )
    front = sorted([r for r in rows if r["pareto"]], key=lambda r: r["bytes"])
    for i, ax in enumerate(axes):
        ax.plot(
            [r["bytes"] / 1e6 for r in front],
            [r["ppl"] for r in front],
            color=TEAL,
            lw=1.2,
        )
        for k, label in [
            ("4", "INT4"),
            ("8", "INT8"),
            ("f", "Float"),
            ("b", "BF16"),
            ("r", "Rank mixed"),
        ]:
            pts = [r for r in rows if r["storage"].startswith(k)]
            if pts:
                ax.scatter(
                    [r["bytes"] / 1e6 for r in pts],
                    [r["ppl"] for r in pts],
                    label=label,
                    s=55,
                )
        ax.set(xlabel="File size (MB)", ylabel="Test perplexity")
        if i:
            ax.set_ylim(5.11, 5.31)
        else:
            ax.legend(fontsize=9)
    save("compression")
    s = read("sensitivity")["rows"]
    ax = plate(
        "The tied table is sensitive to quantisation",
        "One family compressed to group INT4 at a time. Input and readout are temporary untied interventions.",
    )
    bars(
        ax,
        ["Shared table", "Attention", "Feedforward", "Input only", "Readout only"],
        [1000 * r["delta"] for r in s.values()],
        "Development loss increase (millinats / ID)",
    )
    save("sensitivity")
    tok = Tokenizer.load("results/bpe.json")
    axes = plate(
        "Next-token probabilities",
        "First prompt, “Once upon a time”. Temperature 0.8 over the 40 highest logits. The eight largest are shown.",
        2,
    )
    for i, (ax, n) in enumerate(zip(axes, PAIR)):
        p = read("samples_" + n)[0]["top"]
        ax.barh(range(len(p)), [q for _, q in p], color=PALETTE[i])
        ax.set_yticks(range(len(p)), [repr(tok.decode([j])) for j, _ in p])
        ax.invert_yaxis()
        ax.set(xlabel=n[5:].title() + " probability", xlim=(0, 1))
    save("probabilities")
    ax = plate(
        "Evolution of a single Modern prompt",
        "First 98 characters per saved continuation, line breaks preserved as spaces. Full text in base_modern.json.",
    )
    ax.axis("off")
    ax.set_position([0.05, 0.04, 0.9, 0.72])
    for j, key in enumerate(("128", "640", "1280", "3200", "12288")):
        s = read("base_modern")["samples"][key][len("Once upon a time") :].replace(
            "\n", " "
        )[:98]
        ax.text(
            0.0,
            0.91 - j * 0.19,
            f"{int(key) * 8192 / 1e6:.2f}M",
            color=VIOLET,
            weight="bold",
            va="center",
        )
        ax.text(0.14, 0.91 - j * 0.19, textwrap.fill(s, 72), va="center", fontsize=11)
    save("evolution")
    over = read("overlap")
    axes = plate(
        "Local overlap at equal training exposure",
        "Classic checkpoints at 10.49M targets. All 56 prompts. Matching uses case-folded whitespace words.",
        2,
    )
    groups = [
        over[n]
        for n in ["scale_nano", "scale_small", "base_classic_1280", "scale_large"]
    ]
    bars(
        axes[0],
        labels,
        [
            100 * sum(r["matched8"] for r in g) / sum(r["unique8"] for r in g)
            for g in groups
        ],
        "8-grams found in training (%)",
    )
    bars(
        axes[1],
        labels,
        [max(r["longest_at_least_3"] for r in g) for g in groups],
        "Longest span (words)",
        ".0f",
    )
    save("overlap")

    long = read("long_large")
    ax = plate(
        "Classic Large   /   longer training",
        "Separate 30,720-step schedule. Interval training means and fixed packed development losses.",
    )
    for key, label in [("train", "Training"), ("valid", "Development")]:
        ax.plot(
            [r["tokens"] / 1e6 for r in long["history"]],
            [r[key] for r in long["history"]],
            label=label,
            lw=2.5,
        )
    best = next(r for r in long["history"] if r["step"] == long["best"])
    ax.scatter(
        [best["tokens"] / 1e6],
        [best["valid"]],
        s=72,
        color=TEAL,
        zorder=4,
        label="Selected checkpoint",
    )
    ax.set(xlabel="Millions of training targets", ylabel="Cross-entropy (nats / ID)")
    ax.legend()
    save("large")
    rows = read("launch")
    axes = plate(
        "What changes under CUDA Graph replay?",
        "One sequence, 16 forced inputs. Median of ten traces. Capture time and prefill are excluded.",
        2,
    )
    for i, (ax, n) in enumerate(zip(axes, PAIR)):
        data = [r for r in rows if r["model"] == n]
        x = np.arange(len(data))
        for j, (key, label) in enumerate(
            [("eager_tps", "Eager"), ("graph_tps", "Graph replay")]
        ):
            ax.bar(
                x + (j - 0.5) * 0.37, [r[key] for r in data], width=0.36, label=label
            )
        ax.set_xticks(
            x, [str(r["length"]) + "\\n" + r["mode"].title() for r in data], fontsize=9
        )
        ax.set(
            xlabel=n[5:].title() + "   /   terminal prefix (IDs)",
            ylabel="Forced targets / s",
        )
        ax.set_ylim(0, ax.get_ylim()[1] * 1.25)
        ax.legend(ncols=2, fontsize=9, loc="upper left")
    save("launch")
    data = read("domain")["models"]
    ax = plate(
        "Transfer from stories to drama",
        "Matched 10.49M-target runs. Same story tokenizer in both domains. Lower is better.",
    )
    x = np.arange(5)
    for i, (key, name) in enumerate(
        [("stories", "TinyStories"), ("drama", "Tiny Shakespeare")]
    ):
        ax.bar(
            x + (i - 0.5) * 0.37,
            [r[key]["bpb"] for r in list(data.values())[:5]],
            width=0.36,
            label=name,
        )
    ax.set_xticks(x, ["Nano", "Small", "Classic Base", "Modern Base", "Large"])
    ax.set_ylabel("Bits per UTF-8 byte")
    ax.legend(ncols=2)
    ax.set_ylim(0, ax.get_ylim()[1] * 1.2)
    save("domain")


if __name__ == "__main__":
    diagram()
    measured()
