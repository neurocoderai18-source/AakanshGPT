"""Typeset the released V2 study in Markdown and PDF. Run after figures and all studies."""

import json
from pathlib import Path
from statistics import mean, stdev

import matplotlib.font_manager as fm
from reportlab.lib.colors import HexColor
from reportlab.lib.utils import simpleSplit
from reportlab.pdfbase import pdfmetrics as pm
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas

D = Path("v2/docs")
R = Path("v2/results")
F = Path("v2/figures")
TITLE = "AakanshGPT: A Comparative Study of Transformer Architectures, Scaling and Efficient Language Model Inference on Consumer Hardware"
repo = "https://github.com/neurocoderai18-source/AakanshGPT"
ink, blue, purple, pale, muted, white = (
    "#102441",
    "#1058BE",
    "#6438BC",
    "#EDF4FB",
    "#435E77",
    "#FFFFFF",
)


def read(k):
    return json.loads((R / f"{k}.json").read_text())


def table(header, rows):
    return [header.split("|")] + [list(map(str, row)) for row in rows]


def mdtable(rows):
    return "\n".join(
        "| " + " | ".join(row) + " |"
        for row in [rows[0], ["---"] * len(rows[0]), *rows[1:]]
    )


class Book:
    def __init__(self):
        for name, weight in [("A", "normal"), ("B", "bold")]:
            pm.registerFont(
                TTFont(
                    name,
                    fm.findfont(fm.FontProperties(family="DejaVu Sans", weight=weight)),
                )
            )
        self.md = [
            "# " + TITLE,
            "Independent student technical report · V2.0 · No peer review",
            "[Reproduction](reproduce.md) · [Model cards](../MODEL_CARD.md) · [Machine-readable records](../results) · [Figures](../figures)",
        ]
        self.c = Canvas(str(D / "report.pdf"), pagesize=(600, 842), invariant=True)
        self.c.setTitle(TITLE)
        self.c.setAuthor("AakanshGPT student project")
        self.i = 0
        self.cover()

    def text(self, x, y, s, z=10, col=ink, font="A"):
        assert x + pm.stringWidth(s, font, z) <= 590, (s, x, z)
        self.c.setFillColor(HexColor(col))
        self.c.setFont(font, z)
        self.c.drawString(x, y, s)

    def rect(self, x, y, w, h, col):
        self.c.setFillColor(HexColor(col))
        self.c.rect(x, y, w, h, stroke=0, fill=1)

    def cover(self):
        self.rect(0, 0, 600, 842, ink)
        self.rect(0, 832, 600, 10, "#62C6FB")
        self.text(
            46,
            767,
            "INDEPENDENT STUDENT RESEARCH     /     TECHNICAL REPORT       02",
            11,
            "#84D5FF",
            "B",
        )
        self.text(42, 675, "AakanshGPT:", 52, white, "B")
        for i, s in enumerate(
            [
                "A Comparative Study of Transformer",
                "Architectures, Scaling and Efficient",
                "Language Model Inference on",
                "Consumer Hardware",
            ]
        ):
            self.text(46, 609 - i * 37, s, 24, white, "B")
        for left, groups, tint, name in [
            (54, 6, "#7BC9FF", "CLASSIC    /    6 KV"),
            (331, 3, "#BEA9FF", "MODERN    /    3 KV"),
        ]:
            self.text(left, 416, name, 11, tint, "B")
            self.c.setStrokeColor(HexColor(tint))
            self.c.setFillColor(HexColor(tint))
            self.c.setLineWidth(1.4)
            for h in range(6):
                x = left + 6 + h * 39
                end = left + 6 + ((h // (6 // groups) + 0.5) * (6 // groups) - 0.5) * 39
                self.c.line(x, 380, end, 286)
                self.c.circle(x, 380, 5, stroke=0, fill=1)
                self.c.rect(end - 5, 281, 10, 10, stroke=0, fill=1)
        self.text(
            55,
            247,
            "Query routing     /     Each circle denotes one query head. Squares are stored KV groups.",
            10,
            "#ADC6E2",
        )
        self.rect(46, 226, 508, 1, "#405975")
        for j, (k, v) in enumerate(
            [
                ("Classic PPL", "5.380"),
                ("Modern PPL", "5.116"),
                ("Target IDs", "244,477"),
            ]
        ):
            self.text(46 + 175 * j, 168, v, 26, "#BFA9FF", "B")
            self.text(46 + 175 * j, 143, k, 12, white)
        self.text(
            46,
            76,
            "Single-GPU experiments with randomly initialized language models",
            12,
            white,
        )
        self.text(
            46,
            50,
            "AI-assisted implementation and analysis   /   Independent work without peer review",
            10,
            "#AED1EA",
        )
        self.c.showPage()

    def section(self, area, title, source, *items):
        self.i += 1
        c = self.c
        c.bookmarkPage(str(self.i))
        c.addOutlineEntry(title, str(self.i))
        self.text(44, 799, f"AAKANSHGPT     /     {area.upper()}", 10, blue, "B")
        self.text(515, 799, f"{self.i:02}    V2", 10, purple, "B")
        self.rect(44, 780, 512, 1, "#D0DFEE")
        self.text(
            43, 738, title, min(23, 510 / pm.stringWidth(title, "B", 1)), ink, "B"
        )
        self.md.append("## " + title)

        def render(z, draw=False):
            y = 705
            for obj in items:
                if isinstance(obj, list):
                    size = min(z - 0.9, 9.3)
                    widths = [
                        max(pm.stringWidth(s, "B", size) for s in col) + 15
                        for col in zip(*obj)
                    ]
                    if sum(widths) > 512:
                        size *= 512 / sum(widths)
                    assert size >= 6.7, (title, size)
                    widths = [512 * w / sum(widths) for w in widths]
                    height = size + 10
                    for i, row in enumerate(obj):
                        if draw:
                            self.rect(
                                44,
                                y - height + 5,
                                512,
                                height,
                                ink if not i else (pale if i % 2 else "#F8FAFD"),
                            )
                            x = 44
                            for w, s in zip(widths, row):
                                self.text(
                                    x + 5,
                                    y - height + 11,
                                    s,
                                    size,
                                    white if not i else ink,
                                    "B" if not i or s == row[0] else "A",
                                )
                                x += w
                        y -= height
                    y -= 15
                    if draw:
                        self.md.append(mdtable(obj))
                elif obj.startswith("@"):
                    name = obj[1:]
                    w = 492 if z > 10 else 458
                    y -= w / 2
                    if draw:
                        c.drawImage(
                            str(F / (name + ".png")),
                            300 - w / 2,
                            y,
                            width=w,
                            height=w / 2,
                        )
                        self.md.append(f"![{title}](../figures/{name}.png)")
                    y -= 15
                elif obj.startswith("#"):
                    if draw:
                        self.text(44, y - 3, obj[1:], z + 1, blue, "B")
                        self.md.append("### " + obj[1:])
                    y -= z + 12
                else:
                    lines = simpleSplit(obj, "A", z, 507)
                    for line in lines:
                        if draw:
                            self.text(44, y - 3, line, z, ink)
                        y -= z * 1.39
                    y -= 11
                    if draw:
                        self.md.append(obj)
            return y

        for z in [11.4, 11, 10.6, 10.2, 10, 9.7, 9.4, 9.1, 8.8]:
            if render(z) > 58:
                break
        bottom = render(z, True)
        print(self.i, title, round(bottom), z)
        if bottom < 56:
            raise ValueError(title)
        self.rect(44, 57, 512, 1, "#D0DFEE")
        self.text(
            44,
            34,
            "Evidence     /     " + source,
            min(8.6, 508 / pm.stringWidth("Evidence     /     " + source, "A", 1)),
            muted,
        )
        self.md.append(
            "Evidence · "
            + " · ".join(
                f"[{s}](../results/{s}.json)" if (R / (s + ".json")).exists() else s
                for s in source.split(", ")
            )
        )
        c.showPage()

    def finish(self):
        refs = [
            ("Vaswani et al. (2017)", "Attention Is All You Need", "1706.03762"),
            (
                "Su et al. (2021)",
                "RoFormer: Enhanced Transformer with Rotary Position Embedding",
                "2104.09864",
            ),
            (
                "Zhang and Sennrich (2019)",
                "Root Mean Square Layer Normalization",
                "1910.07467",
            ),
            ("Shazeer (2020)", "GLU Variants Improve Transformer", "2002.05202"),
            (
                "Ainslie et al. (2023)",
                "GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints",
                "2305.13245",
            ),
            (
                "Shazeer (2019)",
                "Fast Transformer Decoding: One Write-Head is All You Need",
                "1911.02150",
            ),
            (
                "Hinton, Vinyals and Dean (2015)",
                "Distilling the Knowledge in a Neural Network",
                "1503.02531",
            ),
            (
                "Touvron et al. (2023)",
                "LLaMA: Open and Efficient Foundation Language Models",
                "2302.13971",
            ),
            (
                "Eldan and Li (2023)",
                "TinyStories: How Small Can Language Models Be and Still Speak Coherent English?",
                "2305.07759",
            ),
            (
                "Frantar et al. (2022)",
                "GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers",
                "2210.17323",
            ),
        ]
        self.md.append("## References")
        self.c.bookmarkPage("refs")
        self.c.addOutlineEntry("References", "refs")
        self.text(44, 784, "References", 25, ink, "B")
        self.text(
            44,
            752,
            "Years refer to first arXiv versions. Each entry links to the original paper.",
            10,
            muted,
        )
        for i, (who, name, key) in enumerate(refs, 1):
            y = 761 - i * 59
            link = "https://arxiv.org/abs/" + key
            self.text(44, y, f"[{i}]   {who}", 10, blue, "B")
            self.text(458, y, key, 10, muted)
            for j, t in enumerate(simpleSplit(name, "A", 10, 501)):
                self.text(44, y - 17 - 13 * j, t, 10)
            self.c.linkURL(link, (44, y - 33, 555, y + 11), relative=0)
            self.md.append(f"{i}. {who}. [{name}]({link}).")
        self.text(
            44,
            112,
            "Code, study protocol, model cards and dataset provenance",
            11,
            ink,
            "B",
        )
        self.text(44, 90, repo, 10, blue)
        self.c.linkURL(repo, (44, 84, 530, 104), relative=0)
        self.text(
            44,
            48,
            "Student-defined objectives. Codex assisted with code, execution, analysis and writing.",
            10,
            muted,
        )
        self.c.showPage()
        self.c.save()
        (D / "report.md").write_text("\n\n".join(self.md) + "\n", encoding="utf8")


def main():
    if (
        read("long_large")["history"][-1]["step"] != 30720
        or read("totals")["runs"] != 45
    ):
        raise ValueError(
            "This report is specific to the completed V2 study. Finish the full run ledger first."
        )
    b = Book()
    page = b.section
    q = read("quality")
    runs = read("runs")
    pair = ["base_classic", "base_modern"]
    a, c = pair
    t = read("totals")
    page(
        "Introduction",
        "Abstract and research questions",
        "runs, quality, paired, totals",
        "Two small causal decoders trained from scratch on identical TinyStories windows. For the held-out sample, Modern reduced perplexity by 4.91% while using 48.3% more training time and 27.2% more peak allocated memory. Its smaller key-value state did not deliver a batch-one latency advantage on this laptop.",
        "@comparison",
        "#What can this comparison answer?",
        "How do modern substitutions change quality, training cost and inference under near-equal parameter counts? Which early changes help at Nano scale? At which measured lengths does key-value reuse beat recomputation? Secondary tests cover domain shift, short-budget distillation, compression and retrieval.",
        f"The primary comparison has one seed per Base architecture. Eight smaller variants have three paired seeds each. The release covers {t['runs']} training executions and {t['tokens']:,} processed targets. Repeated designs count toward cost only. This independent student technical project used Codex for implementation, execution, analysis and writing. No pretrained language weights or external generation APIs were used.",
    )
    page(
        "Background",
        "Related work and experimental scope",
        "audit, bridge, replay",
        "The decoder uses causal self-attention [1]. Modern draws on rotary positions [2], RMS normalization [3], gated linear units [4] and grouped KV projections [5,6]. LLaMA [8] motivates the combination of a pre-normalized decoder, rotary positions and gated activations. AakanshGPT is independent and unaffiliated with Meta. All runs begin from random weights, including grouped-query runs.",
        "TinyStories [9] offers short synthetic narratives suited to small models. Online teacher matching follows the soft-target idea in [7]. The storage study uses simple symmetric rounding. GPTQ [10] provides context for more advanced post-training methods with error compensation.",
        "#Audit of the earlier experiment",
        table(
            "V1 model|Parameters|Targets|Original PPL|Fresh PPL",
            [
                [
                    k.title(),
                    f"{p:,}",
                    f"{n:,}",
                    f"{read('audit')['ppl'][k]:.3f}",
                    "5.365" if k == "base" else "Unscored",
                ]
                for k, p, n in [
                    ("nano", 1152128, 8192000),
                    ("small", 5063424, 8192000),
                    ("base", 12318720, 102400000),
                    ("large", 30600704, 8192000),
                ]
            ],
        ),
        "The audit checked selected and latest weights against 29 histories, totaling 218,046,464 targets in 1,157.85 recorded seconds. Base used 749.75 s and 1,306.24 MiB. Reconstructed V1 INT4 achieved 7.705× storage compression and 6.016 perplexity. Values match historical rounding.",
        "The original packed evaluation scored 131,072 targets. Under the new document protocol V1 Base scored 5.425 on 512 screened old stories and 5.365 on the fresh set. These changed denominators explain why the historical score cannot serve as the new Classic control. V1 also gave Base 12.5 times the exposure of each other main size.",
    )
    page(
        "Corpus",
        "A new test set with the old tokenizer",
        "corpus, audit",
        "The historical pipeline verifies the first 100,000,000 bytes of a pinned TinyStories training source, drops the incomplete final document, collapses case and whitespace duplicates and shuffles documents with seed 42. Five percent each go to development and test, rounded down. The training subset supplies 8,000 stories for byte BPE. Refitting reproduced all 3,839 ordered merges. With 256 byte IDs and an end marker this gives 4,096 IDs.",
        table(
            "Stream|Documents|Stored IDs|Distinct IDs",
            [
                [
                    n,
                    f"{v['docs']:,}",
                    f"{v['positions']:,}",
                    f"{v['types']:,}" if "types" in v else "Same BPE",
                ]
                for n, v in read("corpus").items()
                if isinstance(v, dict) and "docs" in v
            ],
        ),
        "The final draw uses complete stories beyond byte 100,000,000 in a verified 153,600,000-byte prefix. After shuffling with seed 2026, screening 2,048 candidates removed 17 exact normalized duplicates. The first 1,024 survivors were reserved. No aligned 256-ID windows repeated in the historical scored slices.",
        "#Screening and boundaries",
        "For each candidate, index the eight smallest CRC32 hashes of five-word shingles. Compare hashed sets for shared anchors and reject Jaccard similarity of at least 0.8. No additional near copies against the reference were flagged. This scalable screen can miss paraphrases, partial copies and pairs without a shared anchor. The training corpus itself can contain similar templates.",
        "Training uses packed stories separated by EOD. The final score resets at story boundaries and excludes EOD targets. Little-endian uint16 streams are memory mapped, verified by digest and staged on device. The 244,477 content IDs cover 955,365 UTF-8 bytes. No raw stories are distributed.",
    )
    page(
        "Foundations",
        "Classic decoder and attention",
        "base_classic, anatomy",
        "@classic",
        "Write X as a batch of T vectors of width D. Classic adds learned position vectors to token embeddings. Each pre-normalized residual sublayer computes x + dropout(f(norm(x))). The two functions are causal attention and a positionwise GELU network. The readout applies the token table transposed after a final norm.",
        "#From dot products to probabilities",
        "For one head let Q, K and V be projections of shape [B,T,k]. With independent unit-variance, zero-mean coordinates, a dot product sums k products of variance one. Dividing by √k controls score variance. Add zero at legal positions and negative infinity at future keys. A = softmax(QKᵀ / √k + mask) normalizes each row over legal keys. AV is the weighted mixture of values.",
        "Concatenate six heads and apply a learned output projection. The readable implementation materializes scores. Training uses PyTorch scaled dot-product attention. Tests compare outputs, check that rows sum to one and verify earlier logits cannot change when future input changes.",
    )
    page(
        "Foundations",
        "Modern decoder and rotary positions",
        "base_modern, probe, probe_native",
        "@modern",
        "Position m rotates query and key coordinate pair j through mωⱼ, where ωⱼ = θ^(−2j/k), θ = 10,000. In each plane (a,b) becomes (a cos φ − b sin φ, a sin φ + b cos φ). Squaring and summing cancels the cross terms, so the length is preserved. For query m and key n, R(mω)ᵀR(nω) = R((n−m)ω). The projected dot product thus depends on relative phase [2].",
        "A cached prefix of length p makes the next chunk use rows p through p+T−1. Previous keys are already rotated. Values are untouched. Frequencies and tables start in FP32 and slices use the projection dtype. Numerical tests cover zero position, sign, norm, shift invariance and split calls.",
        "Modern removes projection biases and uses three KV heads. A synthetic Base probe reached 60.7k targets/s with native grouped-query dispatch and 94.0k with explicit head expansion. Training used the latter. These probes measure short warmed updates, separate from recorded training throughput.",
    )
    page(
        "Foundations",
        "Normalization and feedforward gates",
        "probe, ablation",
        "LayerNorm subtracts the channel mean μ and scales by 1 / √(mean((x−μ)²)+ε), then applies gain and offset. RMSNorm [3] omits centering and offset. Let r² = Σ xᵢ² / D. Dividing by √(r²+ε) gives mean square r²/(r²+ε) before learned gain. The channel output is γᵢxᵢ / √(r²+ε), using ε = 0.00001. A uniform shift generally changes it.",
        "@gates",
        "Classic computes GELU(a)=aΦ(a), where Φ is the standard normal CDF. A gated branch [4] uses g = xW₁, v = xW₃ and h = (g sigmoid(g) ⊙ v)W₂. The derivative into v is scaled by SiLU(g). A single fused projection splits into independent gate and value channels.",
        "Two conventional matrices use roughly 2DF weights. Three gated matrices use 3DF. Equating 3DF with the original 8D² gives F near 8D/3. The actual search also compensates for shared KV, lost position rows and offsets, using the closest multiple of eight across the full model.",
    )
    page(
        "Foundations",
        "Grouping, cache size and counts",
        "probe, config.json",
        "For H query heads, G KV heads and k=D/H, query h reads group floor(hG/H). G=H gives multi-head attention. G=1 gives multi-query attention [6]. Intermediate divisors implement GQA [5]. Six queries and three groups map to 0,0,1,1,2,2. Only grouped tensors persist, although expansion still costs temporary work.",
        "Two arrays per layer give 2LBGtk × bytes per scalar for t stored positions. With L=6, B=1, t=256, k=64 in FP32, Classic needs 4.50 MiB and Modern 2.25 MiB. Preallocation uses capacity instead of live length. Logical cache memory excludes allocator and activation overhead.",
        "#Count every learned scalar once",
        "Let b be the projection bias flag, u=2 for gated FF or 1 otherwise, N=D for RMSNorm or 2D for LayerNorm and P=C for learned positions or 0 for rotary. Per block sum QKV, output, expansion, contraction and two norms. This gives (D+b)(D+2Gk+D+uF) + (F+b)D + 2N. Add L copies to D(V+P)+N. Tying removes a second VD term.",
        table(
            "Size|L / D / H|G modern|F classic / modern|Classic|Modern",
            [
                [
                    x["size"].title(),
                    f"{x['config']['layers']} / {x['config']['width']} / {x['config']['heads']}",
                    y["config"]["kv"],
                    f"{x['config']['hidden']} / {y['config']['hidden']}",
                    f"{x['params']:,}",
                    f"{y['params']:,}",
                ]
                for x, y in zip(read("probe")[::2], read("probe")[1::2])
            ],
        ),
        "Default context is 256, except XL at 512. All pairs differ by under 0.25%. The probe grid describes supported shapes. Only the configurations listed in the training records received data.",
    )

    page(
        "Methods",
        "Training controls and recovery",
        "pilot_classic, pilot_modern, base_classic, base_modern, totals",
        "The laptop used Windows, Ryzen 7 7435HS, about 24 GB system RAM, RTX 4050 Laptop GPU with 6 GiB dedicated VRAM, Python 3.12.10 and PyTorch 2.9.1+cu128. CUDA BF16 autocast with FP32 parameters, fused AdamW and causal SDPA fit the measured sizes. No hardware tuning or cloud training was used.",
        table(
            "Family|Fits|Steps done per fit|Context|Validation cadence",
            [
                ["Small pilot pair", 2, "128", "256", "64"],
                ["Base pair", 2, "12,288", "256", "512"],
                ["Nano variants", 24, "256", "256", "128"],
                ["Classic scale", 3, "1,280", "256", "512"],
                ["Student pair", 2, "640", "256", "128"],
                ["Context", 4, "256", "128 to 1,024", "128"],
                ["Modern XL", 1, "256", "512", "512 + early checks"],
                ["Classic Large", 1, "30,720", "256", "512"],
                ["Fixed widths", 6, "256", "128 to 1,024", "128"],
            ],
        ),
        "The paired Small pilots ended at development losses 4.601 and 4.797. The principal runs used 32 windows of 256 labels per update. A separate CPU generator seeded 951 selected the same starts with replacement for both. Each run records the complete planned order digest. The model seed was 42. Matched seeds do not force identical random initializations or dropout masks.",
        "Weights start with SD 0.02, linear offsets at zero, dropout 0.1. AdamW uses β = (0.9, 0.95), weight decay 0.1 and global gradient norm cap 1. Linear warmup lasts min(200, floor(steps/10)) updates, followed by 0.0006 × (0.55 + 0.45 cos(π × progress)). Extra common milestones supplement periodic checks.",
        "Use the first 32,768 packed development labels. Save the lowest-loss state and a separate recovery file with optimizer, CPU and GPU RNG. XL and KD accumulate two 4,096-target passes. Recoverable backward memory failures halve the microbatch. Clocks include intervals between checks and omit final persistence. Large resumed after step 6,656. Idle time is excluded.",
    )
    page(
        "Primary result",
        "Predictive gains and their cost",
        "quality, document_losses, paired, runs",
        "Given logits z and true ID y, the conditional probability is exp(zᵧ)/Σ exp(zᵢ). Taking minus its natural log gives logsumexp(z)−zᵧ. Sum across valid targets and divide by count for cross-entropy. Exponentiating inverts the geometric mean probability to give perplexity. Divide total nats by ln(2) and the UTF-8 byte count for bits per byte.",
        "Each story starts with an EOD input. Disjoint groups of up to 256 targets use the immediately preceding ID as the first input. Ignore target padding. The final one-seed comparison uses both step 12,288 checkpoints, also their development minima.",
        table(
            "Measure|Classic|Modern",
            [
                ["Train CE, last interval", "1.7315", "1.6656"],
                ["Packed dev CE", "1.7300", "1.6897"],
                ["Test CE", "1.68269", "1.63234"],
                ["Test PPL", "5.37999", "5.11581"],
                ["Top 1 / top 5", "58.23% / 84.23%", "59.22% / 84.97%"],
                ["Bits per byte", "0.62122", "0.60263"],
                ["Targets / second", "133,243", "89,866"],
                ["Seconds", "755.48", "1,120.15"],
                ["Peak allocated MiB", "1,490.95", "1,895.87"],
            ],
        ),
        "#Statistical analysis",
        "For each story retain the two NLL sums and its length. Draw 1,024 shared story indices with replacement 5,000 times using seed 772. Divide each resampled loss-sum difference by the resampled token count. The length-weighted effect on the original set was −0.05035 nats/ID, with a percentile 95% interval [−0.05374, −0.04701]. Modern had lower loss on 81.64% of stories.",
        "The PPL ratio is exp(−0.05035) = 0.95090. This interval describes test sampling conditional on a fixed pair. Story templates may reduce independence. Seed variation remains unmeasured at Base.",
    )
    page(
        "Scaling",
        "Identical checkpoints across sizes",
        "scaling, runs",
        "@learning",
        table(
            "Model|1.05M|5.24M|10.49M|26.21M|52.43M|100.66M",
            [
                [label]
                + [
                    next(
                        (
                            f"{r['valid']:.3f}"
                            for r in read("scaling")
                            if r["step"] == s and r["name"] == k
                        ),
                        "—",
                    )
                    for s in (128, 640, 1280, 3200, 6400, 12288)
                ]
                for label, k in zip(
                    ["Nano", "Small", "Base", "Large", "Modern Base"],
                    ["scale_nano", "scale_small", a, "scale_large", c],
                )
            ],
        ),
        "Entries are measured packed development nats/ID under a shared 12,288-step schedule. The first four rows are Classic. Dashes indicate where short fits stopped. At 10.49M targets the 12.3M Modern Base had a lower loss than 30.6M Classic Large. That comparison combines architecture and capacity.",
        "Modern trailed at the first point and led at the second. At the first recorded loss below 2.0, Modern had processed 25.17M targets in 270 s versus 37.75M in 286 s for Classic. The interval between checks limits time-to-threshold precision. Lower loss at equal tokens does not ensure lower loss at equal time.",
    )
    page(
        "Scaling",
        "Compute, exposure and feasibility",
        "runs, scaling, long_large, xl, totals",
        "@compute",
        "Dense matrix multiplication gives about two operations per parameter and position. Adding two backward products gives the rough proxy 6PN. It excludes attention terms, optimizer work and memory traffic. The Base pair used 7.44 and 7.43 PFLOP by this convention, or 8.17 and 8.18 targets per parameter. The 22.31M-position stream was sampled repeatedly.",
        (
            f"The separate Classic Large schedule completed {runs['long_large']['tokens']:,} targets in {runs['long_large']['seconds'] / 60:.2f} training minutes. Its selected step {runs['long_large']['selected_step']:,} ({q['long_large']['selected_tokens']:,} targets) gave test PPL {q['long_large']['ppl']:.3f}. Its longer cosine horizon and additional exposure prevent an architecture-only comparison."
            if "long_large" in runs
            else "Long run still in progress."
        ),
        f"Modern XL completed 2,097,152 targets at 28,461/s, peak 3,270 MiB and PPL 29.696. This was a trained feasibility trial, 256 of 30,720 planned steps. Completing the schedule would take about 146 more minutes at the observed rate. The study prioritised Base and Large. No 250M or 500M XL result is claimed. Recorded training clocks sum to {t['seconds'] / 60:.2f} minutes, excluding evaluation studies and downtime.",
    )
    ab = read("ablation")
    page(
        "Ablations",
        "What helped early learning?",
        "ablation, runs, short_decode",
        "@ablation",
        table(
            "Variant|Params|Train|Dev|Δ dev ± SD|PPL ± SD",
            [
                [
                    r["variant"],
                    f"{r['params']:,}",
                    f"{r['train']:.3f}",
                    f"{r['valid']:.3f}",
                    f"{r['delta']:+.3f} ± {r['delta_sd']:.3f}",
                    f"{r['test_ppl']:.2f} ± {r['test_ppl_sd']:.2f}",
                ]
                for r in ab
            ],
        ),
        "Each row averages 2,097,152-target fits with seeds 42, 71 and 113. The paired development difference subtracts Classic within seed. The last column is the arithmetic mean of three held-out perplexities. The trio combines rotary, RMS and gated FF with MHA and biases. Modern also groups KV and removes biases.",
        "RoPE alone had the lowest mean early loss. RMSNorm and SwiGLU alone increased it. Width adjustment, three seeds and multiple comparisons make these exploratory contrasts. The short schedule cannot support a claim about convergence.",
    )
    fixed = [
        runs[f"fixed_gqa_{s}"]["valid"] - runs[f"ab_classic_{s}"]["valid"]
        for s in (42, 71, 113)
        if f"fixed_gqa_{s}" in runs
    ]
    page(
        "Ablations",
        "Training and generation costs",
        "ablation, short_decode, totals",
        table(
            "Variant|Train IDs/s|Peak MiB|Seconds|Decode IDs/s ± SD",
            [
                [
                    r["variant"],
                    f"{r['tokens_s']:,.0f}",
                    f"{r['peak_mib']:.0f}",
                    f"{r['seconds']:.2f}",
                    f"{r['generation_tps']:.1f} ± {r['generation_tps_sd']:.1f}",
                ]
                for r in ab
            ],
        ),
        "Timing uses the same laptop. Short decode uses static storage, one sequence, a terminal length of 64 and 16 forced steps with three measured trials. The table gives means over the three model seeds. Differences include hardware drift. Peak allocation measures live PyTorch tensors, including the training streams and any tensors still resident in the process.",
        "#A second grouping control",
        (
            f"With hidden width fixed at 512, GQA changed development loss by {mean(fixed):+.4f} ± {stdev(fixed):.4f} nats/ID across paired seeds. This check changes parameter count to {runs['fixed_gqa_42']['params']:,}. In the primary comparison the compensated GQA effect was −0.0052 ± 0.0018. The fixed-width changes differ in sign across seeds, weakening a claim of a grouping benefit alone."
            if fixed
            else "Fixed-width analysis pending."
        ),
        "The 256-position context run duplicated the Modern seed-42 configuration. Count both physical runs for training cost, but use only the original seed in the paired ablation. Fixed-width context reuses the 256 result. Convergence time is unresolved because a short half-way check and endpoint do not establish a plateau.",
        "The secondary controls were specified after the primary measurements. Model selection continued to use development loss. The full design and exploratory additions are distinguished in protocol.md and extensions.md.",
    )

    cache = read("cache")
    page(
        "Inference",
        "Why the original cache lost",
        "audit, replay, cache, profile",
        "The historical 224-ID greedy benchmark measured 327.3 IDs/s without cache and 239.5 with cache. A five-trial replay on the same V1 weights yielded 333.9 and 252.5. The direction survived. A second protocol uses identical dev inputs and 16 supplied continuation IDs to isolate the model path. This removes divergence from sampling and avoids reading a choice back to Python every step.",
        "The grid tests V1 and both Base models at terminal lengths 32, 64, 128 and 256. Separate Nano models and XL extend coverage through 512 and Nano through 1,024. Batch sizes are one and four. Each trial prefills length minus 16. First-token time includes device argmax. Decode throughput divides batch × 16 by the median decode duration over five trials after two warmups. CUDA events bracket device work, with a final synchronization. P95 pools 80 step times.",
        table(
            "Base / path|Prefill|First|Median|P95|IDs/s|KV MiB|Peak MiB",
            [
                [
                    r["model"][5:].title() + " " + r["mode"],
                    *[
                        f"{r[k]:.2f}"
                        for k in ("prefill_ms", "first_ms", "decode_ms", "p95_ms")
                    ],
                    f"{r['tokens_s']:.0f}",
                    f"{r['kv_bytes'] / 2**20:.2f}",
                    f"{r['peak_mib']:.1f}",
                ]
                for r in cache
                if r["model"] in pair and r["batch"] == 1 and r["length"] == 256
            ],
        ),
        "Latencies are milliseconds at batch one, terminal length 256. FP32 comparisons against a complete pass used atol 0.0005 and rtol 0.0001. All recorded argmax choices matched. Maximum absolute deviation was 0.0000172. Peak includes live weights, reference logits and temporary storage. Logical KV counts allocated capacity for static and current length for dynamic.",
        "Across eight Classic steps, legacy made 96 joins and 48 triangular masks. Dynamic kept 96 joins and dropped those masks. Static replaced joins with 96 slice copies. A lone appended query may read all previous keys. For a chunk of t rows against n keys the last legal column is row + n − t.",
    )
    page(
        "Inference",
        "Where did reuse win?",
        "cache, crossover, profile",
        "@cache",
        "At batch one no Base cache beat full recomputation on the measured grid. At batch four Classic dynamic first won at 256, reaching 1,129 versus 850 IDs/s. Static also won there. Neither optimized Modern path beat full on the same grid. At four sequences the 1,024-capable Nano first won with dynamic caching at 1,024 and XL already won at 256 on its two-point grid.",
        "Smaller model traces show marginal wins followed by losses. A first win denotes an observed point, with no monotonicity guarantee. Ordered trials, background load and the small repetition count limit precision. Batch-one timing near a tie should be repeated.",
        "Full recomputation repeats old projections and attention. Cached paths reuse them but launch many small operations. Removing redundant masks helped relative to the legacy control. Static slicing also has dispatch costs. Host submission and event intervals were similar for these Base trials. This is compatible with dispatch pressure, but host timing includes driver work and possible blocking.",
    )
    if (R / "launch.json").exists():
        traces = read("launch")
        page(
            "Inference",
            "A fixed-trace launch diagnostic",
            "launch, cache",
            "@launch",
            "This secondary test captures a fixed 16-step GPU operation sequence, excluding prefill and any host decisions. Both paths include device argmax and concatenate the answers. The dynamic path begins from the same immutable prefill state. Compare ten paired timings in alternating order after warmup.",
            table(
                "Base|IDs|Mode|Eager/s|Replay/s|Ratio|Capture ms",
                [
                    [
                        r["model"][5:].title(),
                        r["length"],
                        r["mode"],
                        f"{r['eager_tps']:.1f}",
                        f"{r['graph_tps']:.1f}",
                        f"{r['graph_tps'] / r['eager_tps']:.2f}",
                        f"{r['capture_ms']:.1f}",
                    ]
                    for r in traces
                ],
            ),
            f"CUDA Graph replay and eager choices were required to agree. The minimum agreement with a complete pass was {min(r['agreement'] for r in traces):.1%}. The replay-to-eager throughput ratio ranged from {min(r['graph_tps'] / r['eager_tps'] for r in traces):.2f} to {max(r['graph_tps'] / r['eager_tps'] for r in traces):.2f}. The table uses one sequence and fixed buffer addresses.",
            "Replay can reduce both dispatch and allocation overhead. The test cannot identify a pure Python cost in isolation. It omits recapture for changes of shape, real-time token decisions and sampling. The interactive dashboard uses eager CPU generation. Extrapolating graph-trace rates to interactive serving would be misleading.",
        )
    rows = read("long_context")
    page(
        "Context",
        "Longer inputs and retrieval",
        "long_context, fixed_context, cache",
        "@context",
        table(
            "IDs|Dev|Test PPL|Suffix CE|MiB train|KV KiB|64-ID recall|Long recall",
            [
                [
                    r["context"],
                    f"{r['valid']:.3f}",
                    f"{q[r['run']]['ppl']:.2f}",
                    f"{r['suffix_nll']:.3f}",
                    f"{r['peak_mib']:.0f}",
                    r["kv_bytes"] // 1024,
                    f"{r['short']['accuracy']:.1%}",
                    f"{r['long']['accuracy']:.1%}",
                ]
                for r in rows
            ],
        ),
        "Each Modern Nano saw 2.10M targets. The suffix comparison predicts the same final 64 labels in 128 packed windows. Dense attention has LHT² score slots per sequence. KV storage grows linearly. Fixed batch targets reduce the number of sequences as context grows. The original width also changes with the Classic matching budget.",
        "The four-way zero-shot probe shuffles animal-colour facts, inserts development filler and asks for one colour. The 256 trials balance correct labels and query keys. No synthetic trials entered training. Individual words or facts may occur naturally. Results around the 25% baseline, including the short control, provide no reliable evidence of learned retrieval.",
    )
    if (R / "fixed_context.json").exists():
        fc = read("fixed_context")
        page(
            "Context",
            "Controlling the feedforward width",
            "fixed_context, quality, long_context, context_timings",
            "Increasing the reference Classic context adds embedding parameters. The automatic matching rule gave the original Modern Nano more feedforward capacity at longer lengths. A secondary fit holds hidden width at 416 with 1,151,872 parameters throughout. It reuses the original 256 model.",
            table(
                "IDs|Original params|Fixed dev|Fixed test PPL|Suffix CE|Long recall",
                [
                    [
                        r["context"],
                        f"{q[s['run']]['params']:,}",
                        f"{r['valid']:.4f}",
                        f"{q[r['run']]['ppl']:.2f}",
                        f"{r['suffix_nll']:.4f}",
                        f"{r['long']['accuracy']:.2%}",
                    ]
                    for r, s in zip(fc, rows)
                ],
            ),
            "At fixed width the suffix loss rose from 4.281 to 4.348 as length increased, while all four recall scores were 25%. Even at equal width the count and positions of sampled windows change with context. A 1,024-ID window frequently contains multiple stories. Increasing the number of unrelated preceding tokens need not improve predictive quality on the common suffix.",
            table(
                "Fixed Nano|Prefix|Batch|Full ms|Dynamic ms|Static ms",
                [
                    [
                        n,
                        h,
                        bs,
                        *[
                            f"{next(r['decode_ms'] for r in read('context_timings') if r['model'] == n and r['length'] == h and r['batch'] == bs and r['mode'] == m):.3f}"
                            for m in ("full", "dynamic", "static")
                        ],
                    ]
                    for n, h in [
                        ("fixed_ctx_128", 128),
                        ("ctx_256", 256),
                        ("fixed_ctx_512", 512),
                        ("fixed_ctx_1024", 1024),
                    ]
                    for bs in [1, 4]
                ],
            ),
            "The timing rows are median decode milliseconds for the fixed-width models. Each trace ends at capacity. Exact shapes, timings, suffix starts and synthetic label construction are available in the implementation and records.",
        )
    names = ["hard", "kd", c]
    page(
        "Distillation",
        "A larger teacher and a small effect",
        "hard, kd, paired, runs, short_decode",
        "Let p be the frozen teacher softmax at temperature τ and q the corresponding student distribution. KL(p||q) = Σ pᵢ log(pᵢ/qᵢ), the student cross-entropy under p minus teacher entropy. The objective averages 0.5 times ordinary CE and 0.5 times τ²KL at τ=2. Softening reduces both logit derivatives and probability gaps at high temperatures, motivating τ² [7]. Flatten positions before the batch mean.",
        "@distillation",
        table(
            "Model|PPL|Agree|Seconds|File MB|Decode/s",
            [
                [
                    n,
                    f"{q[n]['ppl']:.3f}",
                    f"{read('paired')['teacher_agreement'].get(n, 1):.2%}",
                    f"{runs[n]['seconds']:.2f}",
                    f"{runs[n]['file_bytes'] / 1e6:.2f}",
                    f"{runs[n]['generation_tps']:.1f}",
                ]
                for n in names
            ],
        ),
        "Each Classic Small student used the same 5,242,880 targets. Relative to the trained teacher, the smaller architecture removes 58.85% of parameters and about 59% of file bytes. Both students share that saving. KD used 16 examples per microbatch versus 32 and included online teacher inference. Its time cost was 2.41×. The paired gap was −0.00239 nats [−0.00526, +0.00047]. Teacher agreement fell slightly. No clear advantage emerged.",
    )
    z = read("compression")
    page(
        "Storage",
        "Quantisation and reconstruction",
        "compression, sensitivity",
        "For b-bit signed symmetric quantisation choose Q = 2^(b−1)−1 and s = max(max|w|, 10⁻¹²)/Q per matrix, row or 64-value group. Round w/s and clip to ±Q. Reconstruct by multiplying by s. The nearest grid has half-step error bound before clipping. For INT4 add eight and pack two codes per byte. Keep padding, scales, shapes and container overhead in the actual file size.",
        table(
            "File|Runtime|MB|Ratio|PPL|Agree|Peak MiB|ms|IDs/s",
            [
                [
                    r["storage"],
                    r["runtime"],
                    f"{r['bytes'] / 1e6:.2f}",
                    f"{r['ratio']:.2f}",
                    f"{r['ppl']:.4f}",
                    f"{r['agreement']:.2%}",
                    f"{r['peak_mib']:.1f}",
                    f"{r['decode_ms']:.2f}",
                    f"{r['tokens_s']:.1f}",
                ]
                for r in z
            ],
        ),
        "Scores use Modern Base and agreement with FP32 top-1 predictions. Timing uses static caching at batch one and terminal length 128. Rows labeled fp16 or bf16 runtime use reduced floating-point projections with FP32 RMS reductions and FP32 phase tables before slicing. All integer schemes reconstruct matrices to FP32. Timings omit deserialization and unpacking. There is no native INT4 speed claim.",
        "Group INT4 compressed the file by 7.07× with a PPL increase of 0.118. Whole-tensor INT4 saved more storage but lost substantially more quality. The two floating-point runtimes illustrate why storage dtype and execution dtype belong in separate columns.",
    )
    page(
        "Storage",
        "Which weights need more precision?",
        "compression, sensitivity",
        "@compression",
        "The curve compares measured size and test PPL at reconstructed FP32. Another point dominates if both metrics are no greater and one is smaller. Tiny serialization metadata differences can break numerical ties. Per-family effects were estimated on 128 development stories before scoring the policies.",
        table(
            "Group INT4 intervention|Dev CE|Change in nats",
            [
                [n, f"{r['loss']:.6f}", f"{r['delta']:+.6f}"]
                for n, r in read("sensitivity")["rows"].items()
            ],
        ),
        f"The rank file compressed {z[-1]['ratio']:.2f}× at PPL {z[-1]['ppl']:.3f}. The tied table was most sensitive. Temporary lookup overrides separate input and output effects. The initial threshold promoted no matrices because all penalties were below 0.01. The mixed row thus duplicates group INT4 with FP32 gains. The exploratory rank rule protects only the highest-cost family with group INT8. It was specified from development sensitivity after the first study. Both policies are retained.",
    )

    gen = read("generation")
    page(
        "Generation",
        "What the checkpoints actually wrote",
        "samples_base_classic, samples_base_modern, generation",
        "The fixed suite contains 56 prompts in seven groups spanning beginnings, characters, dialogue, narratives, unusual events, repetition and outside-domain text. The sampler uses temperature 0.8, the top 40 logits and up to 64 new IDs. A seeded uniform table aligns inverse-CDF draws across checkpoints. EOD ends each recorded continuation. The following examples use the first prompt without editorial corrections.",
        "@probabilities",
        "#Classic Base · prompt plus continuation",
        "“"
        + read("samples_" + a)[0]["prompt"]
        + read("samples_" + a)[0]["text"].replace("\n", " ")
        + "”",
        "#Modern Base · prompt plus continuation",
        "“"
        + read("samples_" + c)[0]["prompt"]
        + read("samples_" + c)[0]["text"].replace("\n", " ")
        + "”",
        "The excerpts preserve abrupt endings. Line breaks are displayed as spaces. Raw JSON includes exact strings, first-step scores, IDs and prompt indices. There was no human rating panel.",
    )
    page(
        "Generation",
        "Diversity across checkpoints",
        "generation, base_modern",
        "@evolution",
        table(
            "Model|D1|D2|D3|Repeat|H bits|IDs|Vocab",
            [
                [
                    k,
                    *[
                        f"{r[s]:.3f}"
                        for s in ("distinct1", "distinct2", "distinct3", "repetition")
                    ],
                    f"{r['token_entropy_bits']:.2f}",
                    f"{r['mean_ids']:.1f}",
                    f"{r['vocab_fraction']:.1%}",
                ]
                for k, r in gen.items()
            ],
        ),
        "D1 through D3 average the fraction of distinct case-folded whitespace n-grams per output. Repetition is one minus D3 for eligible outputs and zero for shorter ones. H uses pooled ID frequencies. IDs is mean completion length. Vocab excludes EOD. The time series above uses the separate 48-ID training sampler. Diversity alone cannot distinguish fluent writing from noise.",
    )
    over = read("overlap")
    page(
        "Generalisation",
        "Overlap with training stories",
        "overlap, generation",
        "@overlap",
        table(
            "Model|Exact|With prompt|Longest|8-gram hits|Max Jaccard|Duplicates",
            [
                [
                    k,
                    sum(r["substring"] for r in rows),
                    sum(r["prompt_plus_completion"] for r in rows),
                    max(r["longest_at_least_3"] for r in rows),
                    f"{sum(r['matched8'] for r in rows)} / {sum(r['unique8'] for r in rows)}",
                    f"{max(r['max_trigram_jaccard'] for r in rows):.3f}",
                    gen[k]["duplicates"],
                ]
                for k, rows in over.items()
            ],
        ),
        "Search each training document separately for nonempty raw continuations and complete prompt-output strings. Exact hits include trivial short outputs. Extend case-folded whitespace trigram matches for longest spans in words and count distinct eight-grams per completion. Jaccard uses word trigram sets. The suite cannot establish privacy, originality or the absence of paraphrased memorisation.",
    )
    if (R / "domain.json").exists():
        d = read("domain")
        page(
            "Generalisation",
            "Domain shift under the same tokenizer",
            "domain, corpus",
            f"The V2 story decoders never trained on drama. This exploratory test scores {d['drama_documents']:,} held-out Tiny Shakespeare passages ({d['drama_bytes']:,} UTF-8 bytes) from the separate historical split. The V1 drama experiments used different models. All rows here retain the story BPE and use the same document scoring routine.",
            table(
                "Checkpoint|Story PPL|Drama PPL|Story BPB|Drama BPB",
                [
                    [
                        k,
                        f"{r['stories']['ppl']:.3f}",
                        f"{r['drama']['ppl']:.2f}",
                        f"{r['stories']['bpb']:.3f}",
                        f"{r['drama']['bpb']:.3f}",
                    ]
                    for k, r in d["models"].items()
                ],
            ),
            "@domain",
            f"Modern Base scored {d['models'][c]['drama']['ppl']:.2f} drama PPL versus {d['models'][c]['stories']['ppl']:.2f} on stories. The first five rows give a matched 10,485,760-target comparison. The last rows use their own development-selected exposures. Domain differences include vocabulary, syntax, document length and dialogue format. A domain gap alone cannot isolate training-set memorisation.",
            "V1 used the drama source for separate experiments. This follow-up should be interpreted as a transfer check for the V2 story weights, not an entirely untouched benchmark across the project. An independently sampled natural text corpus and multiple seeds would strengthen this analysis.",
        )
    page(
        "Discussion",
        "Conclusions and limitations",
        "paired, runs, quality, crossover, sensitivity",
        "#The main result",
        "Under a matched number of parameters and training targets, the Modern package gave better held-out predictions on this story distribution. It cost more elapsed time and allocated memory. Which checkpoint to use depends on the resource constraint. The Classic model remained competitive in latency and its V1 predecessor scored similarly when evaluated on the new documents.",
        "#Negative and inconclusive results",
        "The best early Nano variant was simpler than the full package. Single-change results for RMSNorm and the gate did not improve early development loss. Batch-one cache performance remained weak. KD required additional teacher work with an uncertain effect. More addressable positions did not demonstrate reliable retrieval. An absolute sensitivity rule failed to assign any INT8 matrices.",
        "#Limits of inference",
        "One Base training pair, one GPU, repeated sampling of a synthetic corpus, short ablations and no human ratings constrain generalisation. Three seeds allow a dispersion estimate at Nano scale, with considerable uncertainty. Repeated templates may affect the bootstrap. Screening is approximate. The exploratory additions used the already opened evaluation pool, so they require independent confirmation.",
        "#Future work and reproduction",
        "Repeat the Base comparison over independent paired training seeds, specify a time-matched endpoint, test broader text and compare device kernels under real request arrivals. Extend scaling coverage beyond 10.49M across sizes and train a supervised retrieval control with disjoint bindings. The 250M Modern Large and 250M to 500M XL outcomes are unmeasured.",
        "See reproduce.md for installation, verification, fresh-corpus preparation and recovery. The protocol and extension notes separate planned and secondary questions. The student set the objectives. Codex assisted substantially with software, execution, analysis and writing. The work has not undergone peer review.",
    )
    b.finish()


if __name__ == "__main__":
    main()
