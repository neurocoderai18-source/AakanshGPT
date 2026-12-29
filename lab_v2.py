"""Streamlit research lab. All saved views work without torch or a checkpoint."""

import html
import json
import math
from importlib.util import find_spec
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.tokenizer import Tokenizer

st.set_page_config(
    page_title="AakanshGPT Lab • V2", layout="wide", initial_sidebar_state="auto"
)
st.markdown(
    """<style>
.block-container{padding-top:3.5rem;max-width:1450px}
[data-testid="stHeader"]{background:transparent}
[data-testid="stAppDeployButton"]{display:none}
[data-testid="stSidebar"]{border-right:1px solid #283554}
[data-testid="stSidebar"] .stRadio label{padding:.15rem 0}
[data-testid="stMetric"]{background:#121f34;border:1px solid #2c4062;padding:14px;border-radius:12px}
[data-testid="stMetricValue"]{font-size:clamp(1.1rem,1.7vw,1.9rem);color:#e2edff}
h1,h2,h3{letter-spacing:-.035em}
.overline{color:#7bbfff;font:600 12px monospace;letter-spacing:.16em}
.fine{color:#adc4e4;font-size:15px;line-height:1.65}
</style>""",
    unsafe_allow_html=True,
)
OUT = Path("v2/results")
PAIR = ["base_classic", "base_modern"]
NAMES = ["Classic", "Modern"]
BLUE = "#56b0ff"
LILAC = "#b69bff"
MINT = "#68e0c8"
COLORS = [BLUE, LILAC, MINT, "#feb878", "#f191b5"]
SECTIONS = [
    "Research overview",
    "Live generation",
    "Classic vs Modern",
    "Tokenizer",
    "Decoder architecture",
    "Rotary positions",
    "Attention maps",
    "Grouped queries",
    "Training progress",
    "Model scaling",
    "Ablations",
    "KV cache",
    "Distillation",
    "Compression",
    "Memorisation",
    "Conclusions",
]


def read(name):
    return json.loads((OUT / f"{name}.json").read_text())


def label(s):
    st.markdown(f'<div class="overline">{s}</div>', unsafe_allow_html=True)


def plot(fig, title, x="", y="", height=375):
    fig.update_layout(
        title=dict(text=title, x=0.04, font_size=16),
        height=height,
        margin=dict(t=64, b=46, l=48, r=26),
        paper_bgcolor="#111e32",
        plot_bgcolor="#111e32",
        font_color="#dbe6fd",
        colorway=COLORS,
        xaxis_title=x,
        yaxis_title=y,
        legend=dict(orientation="h", y=-0.23),
        hovermode="closest",
    )
    fig.update_xaxes(automargin=True, gridcolor="#273951", zeroline=False)
    fig.update_yaxes(automargin=True, gridcolor="#273951", zeroline=False)
    st.plotly_chart(fig, width="stretch", theme=None)


def metrics(pairs):
    for col, (k, v) in zip(st.columns(len(pairs)), pairs):
        col.metric(k, v)


def curve(names=PAIR, metric="valid"):
    f = go.Figure()
    for name in names:
        run = read(name)
        f.add_scatter(
            x=[p["tokens"] / 1e6 for p in run["history"]],
            y=[p[metric] for p in run["history"]],
            name=name.replace("base_", "").title(),
            mode="lines+markers",
            marker_size=5,
            line_width=2.5,
        )
    plot(
        f,
        {
            "valid": "Development cross-entropy",
            "train": "Training cross-entropy",
            "lr": "Learning rate",
            "tokens_s": "Throughput",
            "peak_mib": "Peak allocation",
            "ppl": "Development perplexity",
        }[metric],
        "Millions of training targets",
        {
            "valid": "nats / ID",
            "train": "nats / ID",
            "tokens_s": "tokens / s",
            "peak_mib": "MiB",
        }.get(metric, metric),
    )


def table(rows):
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")


def summary(names):
    table(
        [
            {
                "Run": n,
                "Parameters": runs[n]["params"],
                "Selected tokens": quality[n]["selected_tokens"],
                "Test PPL": quality[n]["ppl"],
                "Top 1": quality[n]["top1"],
                "Top 5": quality[n]["top5"],
                "Bits / byte": quality[n]["bpb"],
                "Train tok/s": runs[n]["tokens_s"],
                "Peak MiB": runs[n]["peak_mib"],
            }
            for n in names
        ]
    )


def prob_chart(top, name):
    x = [str(i) + " · " + repr(tok.decode([i])) for i, p in top]
    plot(
        go.Figure(
            go.Bar(
                x=x,
                y=[p for i, p in top],
                marker_color=BLUE if name == NAMES[0] else LILAC,
            )
        ),
        name + " • next ID",
        y="Probability",
        height=300,
    )


def selected():
    return PAIR[st.radio("Family", NAMES, horizontal=True, index=1) == NAMES[1]]


with st.sidebar:
    label("AAKANSHGPT   /   V2.1")
    st.subheader("Research lab")
    page = st.radio(
        "Study",
        [f"{i:02}    {s}" for i, s in enumerate(SECTIONS, 1)],
        label_visibility="collapsed",
    )
    st.divider()
    st.caption("RTX 4050 Laptop GPU · TinyStories")
    st.caption("Recorded measurements unless marked live")
i = int(page[:2])
label(f"EXPERIMENTS    /    {i:02}    /    16")
st.title("AakanshGPT Lab" if i == 1 else SECTIONS[i - 1])
tok = Tokenizer.load("results/bpe.json")
runs = read("runs")
quality = read("quality")
paired = read("paired")
delta = paired["modern_minus_classic"]
if i == 1:
    from v2.replication.analysis import (
        LARGE,
        NAMES as MODELS,
        PAIRS,
        SEEDS,
        history,
        read as record,
    )

    st.write(
        "Compare three pairs of Base models and follow the 251.66 million target runs on one RTX 4050 laptop."
    )
    left, right = st.columns(2)
    split = left.radio(
        "Story set",
        ["confirmation", "final"],
        horizontal=True,
        format_func={"confirmation": "New confirmation", "final": "Original V2"}.get,
    )
    endpoint = right.radio(
        "Checkpoint",
        ["terminal", "selected"],
        horizontal=True,
        format_func={
            "terminal": "Final step",
            "selected": "Lowest development loss",
        }.get,
    )
    effects = record("comparison")[endpoint][split]
    stats = effects["base"]
    values = {k: v[endpoint][split] for k, v in record("scores").items()}
    ledger = record("ledger")["rows"]
    metrics(
        [
            ("Classic Base · mean PPL", f"{effects['classic']['ppl']['mean']:.3f}"),
            ("Modern Base · mean PPL", f"{effects['modern']['ppl']['mean']:.3f}"),
            ("Modern Large · PPL", f"{values['large_modern']['ppl']:.3f}"),
            ("Modern XL · PPL", f"{values['xl']['ppl']:.3f}"),
        ]
    )
    st.caption(
        "Lower perplexity is better. Each set contains 1,024 stories. The primary comparison uses the final step on the new stories."
    )
    base, scaling, prompts = st.tabs(
        ["Base by seed", "Large and XL", "Generated stories"]
    )
    with base:
        f = go.Figure()
        for j, family in enumerate(NAMES):
            f.add_scatter(
                x=list(map(str, SEEDS)),
                y=[values[p[j]]["ppl"] for p in PAIRS],
                mode="markers",
                marker_size=15,
                name=family,
            )
        f.update_xaxes(type="category")
        plot(
            f,
            "Held-out perplexity after 100.66M training targets per run",
            "Training seed",
            "Perplexity",
        )
        lo, hi = stats["t95"]
        st.write(
            f"Modern minus Classic averaged {stats['mean']:+.5f} nats per token. The 95% t interval across three seed pairs is [{lo:+.5f}, {hi:+.5f}]. Three pairs provide limited evidence about future seeds."
        )
        table(
            [
                {
                    "Seed": seed,
                    "Classic PPL": values[a]["ppl"],
                    "Modern PPL": values[b]["ppl"],
                    "Loss change": d,
                    "Classic min": ledger[a]["seconds"] / 60,
                    "Modern min": ledger[b]["seconds"] / 60,
                }
                for seed, (a, b), d in zip(SEEDS, PAIRS, stats["values"])
            ]
        )
    with scaling:
        f = go.Figure()
        for k in [*LARGE, "xl"]:
            rows = history(k)["history"]
            f.add_scatter(
                x=[r["tokens"] / 1e6 for r in rows],
                y=[r["valid"] for r in rows],
                name=k.replace("_", " ").title() if k != "xl" else "XL",
                mode="lines",
            )
        plot(
            f,
            "Development loss across the full schedule",
            "Millions of targets",
            "Nats per token",
        )
        table(
            [
                {
                    "Model": k,
                    "PPL": values[k]["ppl"],
                    "Top 1 %": 100 * values[k]["top1"],
                    "Bits per byte": values[k]["bpb"],
                    "Step": ledger[k.removesuffix("_256")][
                        "step" if endpoint == "terminal" else "selected_step"
                    ],
                }
                for k in [*LARGE, "xl", "xl_256"]
            ]
        )
        st.caption(
            "Large shares a training order across both architectures. XL trains at context 512. The xl_256 row rescores the same XL weights with shorter chunks. Each Large and XL run uses seed 42."
        )
    with prompts:
        choice = st.selectbox("Final-step model", MODELS, index=len(MODELS) - 1)
        outputs = record("samples_" + choice)
        j = st.slider("Prompt", 1, len(outputs), 1)
        st.caption(
            "Fixed samples from the released weights with a maximum of 64 generated tokens."
        )
        st.write(outputs[j - 1]["prompt"])
        st.text(outputs[j - 1]["text"])
    st.caption(
        "Sections 02–16 retain the V2.0 studies, including the original seed 42 pair and early XL trial."
    )
elif i == 2:
    available = find_spec("torch") is not None and all(
        Path(f"checkpoints/v2/{n}.pt").exists() for n in PAIR
    )
    live = st.toggle("Live CPU comparison", value=available, disabled=not available)
    if live:
        from v2.api import Compare, compare

        prompt = st.text_area("Shared prompt", "Once upon a time", max_chars=1024)
        a, b, c = st.columns(3)
        temp = a.slider("Temperature", 0.0, 2.0, 0.8)
        k = b.slider("Top K", 0, 200, 40)
        p = c.slider("Top P", 0.1, 1.0, 0.95)
        n = a.slider("Output limit", 8, 192, 64)
        seed = b.number_input("Sampling seed", 0, 100000, 42)
        penalty = c.slider("Repetition penalty", 1.0, 2.0, 1.0)
        if st.button("Generate both", type="primary", disabled=not prompt):
            with st.spinner("Decoding on this computer"):
                out = compare(
                    Compare(
                        text=prompt,
                        temperature=temp,
                        k=k,
                        p=p,
                        seed=seed,
                        limit=n,
                        penalty=penalty,
                    )
                )
            for col, name, display in zip(st.columns(2), PAIR, NAMES):
                with col:
                    st.subheader(display)
                    st.text(prompt + out[name]["continuation"])
                    prob_chart([(r["id"], r["p"]) for r in out[name]["first"]], display)
    else:
        st.info(
            "Saved outputs · 56 prompts · temperature 0.8 · top 40 · up to 64 IDs. Install both Base files for live inference."
        )
        rows = read("samples_base_classic")
        j = st.selectbox(
            "Saved prompt",
            list(range(len(rows))),
            format_func=lambda j: rows[j]["prompt"],
        )
        for col, n, d in zip(st.columns(2), PAIR, NAMES):
            with col:
                s = read("samples_" + n)[j]
                st.subheader(d)
                st.text(s["prompt"] + s["text"])
                prob_chart(s["top"], d)
elif i == 3:
    summary(PAIR)
    st.subheader("Matched conditions")
    st.write(
        "The same BPE, sample order, dropout rate, 256-token context and AdamW schedule. Both start from random weights. The feedforward width compensates for other parameter changes."
    )
    st.dataframe(pd.DataFrame({n: read(n)["config"] for n in PAIR}).astype(str))
    f = go.Figure()
    for n, d in zip(PAIR, NAMES):
        points = read("document_losses")[n]
        f.add_histogram(x=[a / b for a, b in points], name=d, opacity=0.64)
    plot(f.update_layout(barmode="overlay"), "Per-story loss", "Nats / ID", "Stories")
elif i == 4:
    text = st.text_area(
        "UTF-8 text", "A little fox found a blue umbrella.", max_chars=1024
    )
    ids = tok.encode(text)
    metrics(
        [
            ("Characters", len(text)),
            ("UTF-8 bytes", len(text.encode())),
            ("BPE IDs", len(ids)),
        ]
    )
    st.markdown(
        "".join(
            f'<span style="display:inline-block;background:{["#274879", "#483773", "#195158"][j % 3]};padding:8px;margin:3px;border-radius:6px;white-space:pre-wrap">{html.escape(tok.decode([v]))} · {v}</span>'
            for j, v in enumerate(ids)
        ),
        unsafe_allow_html=True,
    )
    st.caption(
        "Single tokens may contain fragments of multibyte characters. Decoding concatenated bytes restores the text."
    )
    if ids:
        v = st.selectbox("Token ID", sorted(set(ids)))
        st.code(str(tok.table[v]))
        st.write(
            f"Merge rank {v - 255} joins IDs {list(tok.ranks)[v - 256]}"
            if v >= 256
            else "Original byte"
        )
elif i == 5:
    name = selected()
    c = read(name)["config"]
    t = st.slider("Input positions", 1, c["context"], 64)
    d, h, g, f = c["width"], c["heads"], c["kv"], c["hidden"]
    st.code(
        f"IDs [1,{t}]  →  embeddings [1,{t},{d}]\n   ↓\n{c['layers']} × pre-norm residual blocks\n   ├─ Q [1,{h},{t},{d // h}]  K,V [1,{g},{t},{d // h}]\n   ├─ causal attention → [{t},{d}] per example\n   └─ {('SwiGLU' if c['swiglu'] else 'GELU')} → [{t},{f}] → [{t},{d}]\n   ↓\nfinal norm → tied readout [1,{t},4096]"
    )
    st.write(
        "RoPE rotates projected queries and keys. RMSNorm scales activations without centering."
        if c["rope"]
        else "Classic adds learned positions to token vectors and uses LayerNorm with learned gain and offset."
    )
    st.metric("Trainable parameters", f"{runs[name]['params']:,}")
elif i == 6:
    a, b = st.columns(2)
    j = a.slider("Channel pair", 0, 31, 4)
    pos = b.slider("Position", 0, 1023, 19)
    freq = 10000 ** (-2 * j / 64)
    angles = [freq * n for n in range(pos + 1)]
    f = go.Figure()
    f.add_scatter(
        x=[math.cos(t) for t in angles],
        y=[math.sin(t) for t in angles],
        mode="markers",
        marker=dict(color=list(range(pos + 1)), colorscale="Blues", size=6),
        name="Positions",
    )
    f.add_scatter(
        x=[0, math.cos(angles[-1])],
        y=[0, math.sin(angles[-1])],
        name="Selected",
        line_width=4,
    )
    f.update_xaxes(range=[-1.15, 1.15])
    f.update_yaxes(scaleanchor="x", range=[-1.15, 1.15])
    plot(f, "Analytic rotation of a unit vector", "Even channel", "Odd channel", 460)
    st.write(
        f"Frequency {freq:.6f} radians per position. This diagram is mathematical. The trained Base context ends at position 255."
    )
elif i == 7:
    r = read("anatomy")
    st.write(r["text"])
    c1, c2, c3 = st.columns(3)
    name = c1.selectbox("Checkpoint", PAIR, index=1)
    layer = c2.slider("Layer", 1, 6, 4)
    head = c3.slider("Query head", 1, 6, 3)
    labels = [f"{k} {s}" for k, s in enumerate(r["labels"])]
    matrix = r[name]["maps"][layer - 1][head - 1]
    f = go.Figure(
        go.Heatmap(z=matrix, x=labels, y=labels, zmin=0, zmax=1, colorscale="Blues")
    )
    plot(
        f.update_yaxes(autorange="reversed"),
        "Recorded attention probabilities",
        "Key",
        "Query",
        495,
    )
    idx = st.selectbox(
        "Next-token scores after", range(len(labels)), format_func=lambda k: labels[k]
    )
    prob_chart(
        list(zip(r[name]["ids"][idx], r[name]["probs"][idx])), NAMES[PAIR.index(name)]
    )
    st.caption(
        "Routing weights alone cannot establish the causal importance of a token."
    )
elif i == 8:
    g = st.select_slider("KV heads", options=[1, 2, 3, 6], value=3)
    length = st.slider("Cached positions", 1, 256, 128)
    batch = st.slider("Batch size", 1, 16, 1)
    f = go.Figure()
    for h in range(6):
        k = h // (6 // g)
        f.add_scatter(
            x=[0, 1],
            y=[h, (k + 0.5) * 6 / g - 0.5],
            text=[f"Q{h + 1}", f"KV{k + 1}"],
            mode="lines+markers+text",
            textposition="top center",
            showlegend=False,
            line_color=COLORS[k % 5],
        )
    f.update_xaxes(visible=False, range=[-0.2, 1.2])
    f.update_yaxes(visible=False, range=[-1, 6])
    plot(f, "Query routing • six heads")
    st.metric(
        "Logical FP32 K + V for six layers",
        f"{2 * 6 * length * 64 * g * batch * 4 / 2**20:.2f} MiB",
    )
    st.caption(
        "One KV head gives multi-query attention. Six give standard multi-head attention. Modern Base stores three."
    )
elif i == 9:
    name = st.selectbox("Run", list(runs))
    curve(
        [name],
        st.selectbox(
            "Measure", ["valid", "train", "lr", "ppl", "tokens_s", "peak_mib"]
        ),
    )
    table(read(name)["history"])
    st.caption(
        "Recorded interval means and cumulative wall-clock throughput. See the local queue log during new training."
    )
elif i == 10:
    st.caption(
        "Classic scales share the first 10.49M training targets. Larger budgets appear only where measured."
    )
    rows = read("scaling")
    x = st.selectbox("Horizontal axis", ["tokens", "approx_flops", "seconds"])
    f = go.Figure()
    for n in [
        "scale_nano",
        "scale_small",
        "base_classic",
        "scale_large",
        "base_modern",
    ]:
        points = [r for r in rows if r["name"] == n]
        f.add_scatter(x=[r[x] for r in points], y=[r["valid"] for r in points], name=n)
    plot(f, "Matched milestones", x, "Development nats / ID")
    table([r for r in rows if r["step"] == 1280])
    st.caption(
        "Compute is estimated as six times parameters times targets. Models can have different kernel costs."
    )
    st.subheader("V2.0 Classic Large and XL pilot")
    st.info("See Research overview for the full Modern Large and XL schedules.")
    st.caption(
        "A separate cosine horizon. Compare the training and validation histories within this run."
    )
    curve(["long_large"])
    summary(["long_large", "xl"])
elif i == 11:
    rows = read("ablation")
    f = go.Figure(
        go.Bar(
            x=[r["variant"] for r in rows],
            y=[r["delta"] for r in rows],
            error_y=dict(type="data", array=[r["delta_sd"] for r in rows]),
            marker_color=[BLUE if r["delta"] < 0 else LILAC for r in rows],
        )
    )
    plot(
        f,
        "Change vs Classic • paired seed mean ± sample SD",
        y="Development Δ nats / ID",
    )
    st.caption(
        "Lower is better. Each variant has three seeds. Hidden widths are adjusted to match parameter budgets."
    )
    table([{k: v for k, v in r.items() if k != "paired"} for r in rows])
elif i == 12:
    records = read("cache")
    a, b = st.columns(2)
    n = a.selectbox("Model", list(dict.fromkeys(r["model"] for r in records)), index=1)
    batch = b.radio("Batch size", [1, 4], horizontal=True)
    y = st.selectbox(
        "Measure",
        [
            "decode_ms",
            "p95_ms",
            "prefill_ms",
            "first_ms",
            "tokens_s",
            "peak_mib",
            "kv_bytes",
            "host_submit_ms",
        ],
    )
    rows = [r for r in records if r["model"] == n and r["batch"] == batch]
    f = go.Figure()
    for mode in dict.fromkeys(r["mode"] for r in rows):
        items = [r for r in rows if r["mode"] == mode]
        f.add_scatter(
            x=[r["length"] for r in items], y=[r[y] for r in items], name=mode
        )
    plot(f, "Fixed continuation benchmark", "Largest prefix (IDs)", y)
    st.write(
        "Full recomputes the prefix. Legacy concatenates and masks. Dynamic removes redundant single-token masks. Static writes into reserved capacity."
    )
    table([{k: v for k, v in r.items() if k != "trials"} for r in rows])
    if n in PAIR and batch == 1:
        st.subheader("CUDA Graph diagnostic")
        st.caption(
            "Separate trials with 16 fixed inputs and identical buffer addresses. Replay excludes capture, prefill and live sampling."
        )
        traces = [r for r in read("launch") if r["model"] == n]
        chart = go.Figure()
        for k in ("eager_tps", "graph_tps"):
            chart.add_bar(
                x=[f"{r['length']} · {r['mode']}" for r in traces],
                y=[r[k] for r in traces],
                name="Eager" if k == "eager_tps" else "Graph replay",
            )
        plot(
            chart,
            "Impact of replay on fixed operations",
            "Terminal prefix and path",
            "Forced targets / second",
        )
        table([{k: v for k, v in r.items() if k != "trials_ms"} for r in traces])
elif i == 13:
    st.write(
        "The selected Modern Base teacher supplies a temperature-two distribution. Both students have the same architecture and see the same tokens."
    )
    curve(["hard", "kd"])
    summary(["hard", "kd", "base_modern"])
    table(
        [
            {
                "Student": n,
                "Seconds": runs[n]["seconds"],
                "Teacher agreement": paired["teacher_agreement"][n],
                "Decode IDs/s": runs[n]["generation_tps"],
            }
            for n in ("hard", "kd")
        ]
    )
    st.caption(
        "Cost includes online teacher inference. The distilled loss mixes half hard-label CE and half temperature-scaled KL."
    )
elif i == 14:
    rows = read("compression")
    f = go.Figure()
    for cls in ("fp32", "fp16", "bf16"):
        sub = [r for r in rows if r["runtime"] == cls]
        f.add_scatter(
            x=[r["bytes"] / 1e6 for r in sub],
            y=[r["ppl"] for r in sub],
            text=[r["storage"] for r in sub],
            mode="markers",
            marker_size=12,
            name=cls + " execution",
        )
    plot(f, "Quality vs actual serialized size", "MB", "Test perplexity")
    table(
        [
            {
                k: r[k]
                for k in (
                    "storage",
                    "runtime",
                    "ratio",
                    "ppl",
                    "agreement",
                    "peak_mib",
                    "tokens_s",
                    "decode_ms",
                    "pareto",
                )
            }
            for r in rows
        ]
    )
    st.write(
        "Integer codes are reconstructed to FP32. The two reduced-precision runtime rows use floating-point kernels."
    )
    st.json(read("sensitivity"))
elif i == 15:
    overlaps = read("overlap")
    name = st.selectbox("Checkpoint", list(overlaps))
    s = overlaps[name]
    metrics(
        [
            ("Exact substrings", sum(r["substring"] for r in s)),
            ("Longest span", max(r["longest_at_least_3"] for r in s)),
            ("Duplicate outputs", read("generation")[name]["duplicates"]),
        ]
    )
    table(s)
    st.caption(
        "Lengths are whitespace words. Exact substring uses raw case-sensitive text. The prompt suite is small and cannot rule out memorisation."
    )
else:
    st.caption(
        "Original V2.0 findings. The research overview adds two Base seeds and the full Large and XL results."
    )
    st.markdown(Path("v2/docs/findings.md").read_text(encoding="utf8"))
    table(
        [
            dict(
                context=r["context"],
                long_accuracy=r["long"]["accuracy"],
                short_accuracy=r["short"]["accuracy"],
                suffix_nll=r["suffix_nll"],
            )
            for r in read("long_context")
        ]
    )
    st.caption(
        "Second context sweep holds the hidden width at 416 and the parameter count at 1,151,872."
    )
    if (OUT / "fixed_context.json").exists():
        table(
            [
                dict(
                    context=r["context"],
                    long_accuracy=r["long"]["accuracy"],
                    suffix_nll=r["suffix_nll"],
                )
                for r in read("fixed_context")
            ]
        )
    st.subheader("Transfer to drama")
    st.caption(
        "Secondary held-out comparison under the same story tokenizer. Lower bits per byte indicate better prediction."
    )
    table(
        [
            dict(
                checkpoint=n, story_bpb=r["stories"]["bpb"], drama_bpb=r["drama"]["bpb"]
            )
            for n, r in read("domain")["models"].items()
        ]
    )
    st.code(
        "python -m v2.train pilot principal ablation scale student context flagship extend-large controls\npython -m v2.study\npython -m v2.figures"
    )
