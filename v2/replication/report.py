"""Generate the V2.1 supplement from the published results."""

from statistics import mean

from v2 import figures as fig, report as book
from v2.report import table
from .analysis import LARGE, NAMES, PAIRS, ROOT, SEEDS, history, read


class Supplement(book.Book):
    def cover(self):
        self.md = [
            "# " + book.TITLE,
            "[Protocol](protocol.md) · [Reproduction](reproduce.md) · [Model card](MODEL_CARD.md) · [Results](results)",
        ]


def main():
    book.TITLE = "AakanshGPT V2.1 · Three Base seeds and longer runs"
    book.D = ROOT
    book.R = ROOT / "results"
    book.F = fig.OUT = ROOT / "figures"
    fig.OUT.mkdir(exist_ok=True)
    scores = read("scores")
    comparison = read("comparison")
    costs = read("ledger")
    rows = costs["rows"]
    result = comparison["terminal"]["confirmation"]
    base = result["base"]

    def ppl(n, s="confirmation", e="terminal"):
        return scores[n][e][s]["ppl"]

    def bounds(pair):
        return f"[{pair[0]:+.5f}, {pair[1]:+.5f}]"

    def label(n):
        return n.replace("_", " ").title().replace("Xl", "XL")

    ax, bx = fig.plate(
        "Base results by training seed",
        "Final update on 1,024 new stories     /     100.66 million training targets per run",
        2,
    )
    for i, metric in enumerate(("Classic", "Modern")):
        for a, vals in [
            (ax, [ppl(p[i]) for p in PAIRS]),
            (bx, [rows[p[i]]["seconds"] / 60 for p in PAIRS]),
        ]:
            a.bar([x + i * 0.35 for x in range(3)], vals, width=0.33, label=metric)
            a.set_xticks([0.175, 1.175, 2.175], list(map(str, SEEDS)))
            a.set_xlabel("Training seed")
            for j, v in enumerate(vals):
                a.text(
                    j + i * 0.35,
                    v + 0.02 * max(vals),
                    f"{v:.2f}",
                    ha="center",
                    fontsize=9,
                )
            a.set_ylim(0, max(a.get_ylim()[1], max(vals) * 1.3))
    ax.set_ylabel("Perplexity")
    bx.set_ylabel("Training minutes")
    ax.legend(ncol=2, loc="upper center")
    fig.save("base")
    ax, bx = fig.plate(
        "Learning curves at 251.66 million targets",
        "Development cross-entropy in nats per token     /     Full history and final 100 million targets",
        2,
    )
    for n in [*LARGE, "xl"]:
        h = history(n)["history"]
        for a, start in [(ax, 0), (bx, 150)]:
            points = [
                (r["tokens"] / 1e6, r["valid"]) for r in h if r["tokens"] / 1e6 >= start
            ]
            a.plot(*zip(*points), label=label(n), linewidth=2)
            a.set_xlabel("Millions of targets")
    ax.legend()
    fig.save("curves")
    b = Supplement()
    times = [mean(rows[p[i]]["seconds"] for p in PAIRS) for i in (0, 1)]
    b.section(
        "V2.1   /   Paired replication",
        "Does Modern improve Base across seeds?",
        "comparison, scores, ledger",
        f"Modern reached lower confirmation loss in {base['lower']} of three matched pairs. Its geometric mean perplexity change was {(base['geometric_ppl_ratio'] - 1) * 100:+.2f}%. Mean training time changed by {(times[1] / times[0] - 1) * 100:+.1f}% on this RTX 4050 laptop.",
        "@base",
        table(
            "Seed|Classic PPL|Modern PPL|Loss change|Classic min|Modern min",
            [
                [
                    seed,
                    f"{ppl(a):.4f}",
                    f"{ppl(c):.4f}",
                    f"{d:+.5f}",
                    f"{rows[a]['seconds'] / 60:.2f}",
                    f"{rows[c]['seconds'] / 60:.2f}",
                ]
                for seed, (a, c), d in zip(SEEDS, PAIRS, base["values"])
            ],
        ),
        f"Modern minus Classic averaged {base['mean']:+.5f} nats per token (sample SD {base['sd']:.5f}). The 95% paired t interval was {bounds(base['t95'])}. It assumes approximately normal independent seed differences. With two degrees of freedom that assumption is hard to assess.",
        f"Resampling stories instead, the 95% paired interval was {bounds(result['stories']['base']['ci95'])}. This holds the six fitted models fixed. The two intervals answer different questions.",
        "Seed 42 came from V2.0. Seeds 71 and 113 change initialization and window order together. The Modern package combines rotary positions, RMSNorm, SwiGLU, grouped queries and bias removal. These pairs cannot isolate individual components.",
    )
    b.section(
        "V2.1   /   Scaling",
        "Large and XL at the same target count",
        "scores, large_modern, xl, ledger",
        "@curves",
        table(
            "Model|Params|Context|Best step|Final PPL|Best-dev PPL",
            [
                [
                    label(n),
                    f"{rows[n]['params']:,}",
                    history(n)["config"]["context"],
                    f"{rows[n]['selected_step']:,}",
                    f"{ppl(n):.4f}",
                    f"{ppl(n, e='selected'):.4f}",
                ]
                for n in [*LARGE, "xl"]
            ],
        ),
        f"Large used identical training windows and context 256. On confirmation stories the final Modern minus Classic loss was {result['large_delta']:+.5f} nats per token. The paired story interval was {bounds(result['stories']['large']['ci95'])}. Both models used seed 42, so this gives no estimate of training variance.",
        f"XL continued from update 256 to 30,720. Its lowest development loss occurred at step {rows['xl']['selected_step']:,}. The table scores both endpoints on confirmation stories. Release files use the final update.",
        f"Scoring the same final XL weights in 256-token chunks gave PPL {ppl('xl_256'):.4f}, compared with {ppl('xl'):.4f} at 512. This changes available history at evaluation. Training context, window starts and architecture still differ from Large.",
    )
    b.section(
        "V2.1   /   Evaluation",
        "How checkpoint choice affects the result",
        "scores, comparison, confirmation, corpus",
        "Perplexity on both test sets. Final refers to the fixed last update. Selected uses the lowest development loss observed during training. The original stories were already scored in V2.0.",
        table(
            "Model|New final|New selected|Original final|Original selected",
            [
                [label(n)]
                + [
                    f"{ppl(n, s, e):.4f}"
                    for s in ("confirmation", "final")
                    for e in ("terminal", "selected")
                ]
                for n in NAMES
            ],
        ),
        "#Two sets of 1,024 stories",
        "The confirmation set contains 239,132 content tokens and the original test contains 244,477. We used the next 2,048 shuffled candidates from the pinned TinyStories prefix. Screening against all earlier splits and candidates removed 37 exact matches. An approximate five-word overlap screen flagged no additional near copies. It can miss paraphrases.",
        "Each story starts with a delimiter. Subsequent chunks start with the preceding token. Score each content token once and exclude padding and terminal delimiters. Perplexity is the exponential of total negative log likelihood divided by content tokens.",
        "For each of 5,000 bootstrap draws we resampled whole story indices with replacement across both arms, averaging Base loss sums over seeds before dividing by the sampled token count. The reported bounds are the 2.5th and 97.5th percentiles.",
    )
    runtime = read("runtime")

    def rate(n, mode):
        return next(
            r["tokens_s"]
            for r in runtime[n]
            if r["length"] == 256 and r["mode"] == mode
        )

    b.section(
        "V2.1   /   Systems",
        "Training cost and decoding speed",
        "runtime, ledger, generation",
        table(
            "Model|Train min|Train ID/s|Peak MiB|Full|Dynamic|Static",
            [
                [
                    label(n),
                    f"{r['seconds'] / 60:.1f}",
                    f"{r['tokens_s']:,.0f}",
                    f"{r['peak_mib']:,.0f}",
                ]
                + [f"{rate(n, m):.1f}" for m in ("full", "dynamic", "static")]
                for n, r in rows.items()
            ],
        ),
        "The last three columns show FP32 decode tokens per second at batch one, with a 240-token prompt and 16 forced steps. Each path passed a logit comparison before warmup and five timed trials. Full recomputes the prefix. Dynamic grows a key/value cache. Static preallocates it. Small timing differences can reflect laptop power and host load.",
        f"Five new fits and the XL continuation added {costs['added_tokens']:,} targets and {costs['added_seconds'] / 3600:.2f} training hours. Cumulative V2 totals are {costs['cumulative_fits']} fits, {costs['cumulative_tokens']:,} targets and {costs['cumulative_seconds'] / 3600:.2f} hours. The original pilot counts once. Timings exclude downtime and discarded progress after interruptions.",
        "Training used BF16 autocast, AdamW, 8,192 targets per step and cosine decay. The queue restored Modern Base seed 113 at step 6,656 and Modern Large at 4,608. The reported peak is framework allocation during each fit.",
        "#Scope and authorship",
        "TinyStories is synthetic English fiction. Models can repeat training phrases and have no instruction tuning or factual guarantees. The 56 shared prompts per model support inspection only. No human preference study was performed.",
        "Aakansh specified the objectives. OpenAI Codex substantially assisted with design, implementation, training, analysis and writing. Independent student research without peer review. See the project repository for the protocol, references and verification commands.",
    )
    b.c.save()
    (ROOT / "report.md").write_text(
        ("\n\n".join(b.md) + "\n")
        .replace("](../results/", "](results/")
        .replace("](../figures/", "](figures/"),
        encoding="utf8",
    )


if __name__ == "__main__":
    main()
