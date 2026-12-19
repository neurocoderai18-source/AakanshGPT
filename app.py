"""AakanshGPT Lab. All views except live sampling work without weights or torch."""

import html
import json
import time
from pathlib import Path
from importlib.util import find_spec

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.tokenizer import Tokenizer

st.set_page_config(page_title="AakanshGPT Lab", layout="wide")
st.markdown(
    """<style>
header[data-testid="stHeader"] {background:transparent}
[data-testid="stAppDeployButton"] {display:none}
.block-container {padding-top:3.6rem;max-width:1280px}
h1,h2,h3{letter-spacing:-.035em}
[data-testid="stMetric"] {background:#141e30;border:1px solid #293550;border-radius:14px;padding:12px}
[data-testid="stMetricValue"] {font-size:clamp(1.05rem,1.6vw,1.7rem);color:#c9d8ff}
[data-testid="stSidebar"] {border-right:1px solid #26314a}
[data-testid="stSidebar"] .stRadio label {padding:6px 2px}
.eyebrow {font:600 12px monospace;letter-spacing:2px;color:#8dacff}
.chip {display:inline-block;border-radius:6px;margin:3px;padding:7px 10px;white-space:pre-wrap}
</style>""",
    unsafe_allow_html=True,
)


def read(name):
    return json.loads(Path(f"results/{name}.json").read_text())


def line(rows, key, ys, title):
    f = go.Figure()
    for y in ys:
        f.add_scatter(
            x=[r[key] for r in rows],
            y=[r[y] for r in rows],
            name=y,
            mode="lines+markers",
            line_width=3,
            marker_size=5,
        )
    chart(f, title, key)


def chart(f, title, x="", height=345):
    f.update_yaxes(automargin=True)
    f.update_layout(
        title=dict(text=title, font_size=15, x=0.04),
        height=height,
        xaxis_title=x,
        margin=dict(l=20, r=20, t=55, b=35),
        paper_bgcolor="#111a2b",
        plot_bgcolor="#111a2b",
        font_color="#cddafa",
        colorway=["#68b2ff", "#be96ff", "#53dec9"],
        legend=dict(orientation="h", y=0.99, x=1, xanchor="right"),
    )
    st.plotly_chart(f, theme=None, width="stretch")


sections = [
    "Overview",
    "Text generation",
    "Tokenizer explorer",
    "Transformer anatomy",
    "Attention explorer",
    "Training monitor",
    "Model scaling",
    "Sampling lab",
    "Inference",
    "Research findings",
]
with st.sidebar:
    st.markdown('<div class="eyebrow">AAKANSHGPT / LAB</div>', unsafe_allow_html=True)
    st.subheader("Experiment index")
    page = st.radio(
        "Section",
        [f"{i + 1:02}   {s}" for i, s in enumerate(sections)],
        label_visibility="collapsed",
    )
    st.divider()
    st.caption("LOCAL RESEARCH BUILD   /   01")
    st.caption("Saved measurements · RTX 4050 Laptop GPU")
i = int(page[:2])
st.markdown(
    f'<div class="eyebrow">STUDY {i:02}   /   SMALL LANGUAGE MODELS</div>',
    unsafe_allow_html=True,
)
st.title("AakanshGPT Lab" if i == 1 else sections[i - 1])
base = read("base")
last = base["history"][-1]
tok = Tokenizer.load("results/bpe.json")
names = ["nano", "small", "base", "large"]
if i == 1:
    st.write(
        "A decoder trained from random weights on short English stories. Explore the training run, inspect individual heads and compare inference costs."
    )
    metrics = [
        ("Base parameters", f"{base['params']:,}"),
        ("Training tokens", f"{last['tokens'] / 1e6:.1f} M"),
        ("Validation loss", f"{last['valid']:.3f}"),
        ("Test perplexity", f"{read('scores')[2]['ppl']:.2f}"),
    ]
    for col, (label, value) in zip(st.columns(4), metrics):
        col.metric(label, value)
    a, b = st.columns([3, 2])
    with a:
        line(
            base["history"], "tokens", ["train", "valid"], "Base loss · nats per token"
        )
    with b:
        st.subheader("Inside Base")
        st.write(
            "6 decoder blocks · 6 heads × 64 channels · 256 positions · 4,096 byte BPE IDs"
        )
        st.caption("GENERATION  /  SAVED OUTPUT")
        st.write(base["samples"][str(base["steps"])])
    st.subheader("Data and compute")
    st.dataframe(
        pd.DataFrame(
            {k: v for k, v in read("stories")["bpe"].items() if k != "vocab"}
        ).T[["docs", "tokens", "words", "bytes"]]
    )
    st.write(
        base["device"],
        "· BF16 autocast ·",
        round(last["peak_MiB"]),
        "MiB peak tensor allocation",
    )
    st.write("See Research findings for the controlled sweeps and limitations.")
elif i == 2:
    name = st.selectbox("Checkpoint", names, 2)
    saved = read(name)
    live = (
        find_spec("torch") is not None and Path(f"checkpoints/{name}.best.pt").exists()
    )
    if live:
        from src.generation import load, stream

        @st.cache_resource
        def model(name, stamp):
            return load(name)

        prompt = st.text_area("Prompt", "Once upon a time", max_chars=1024)
        a, b = st.columns(2)
        t = a.slider("Temperature", 0.0, 2.0, 0.8)
        k = a.slider("Top K", 0, 200, 40)
        p = b.slider("Top P", 0.05, 1.0, 0.95)
        n = b.slider("Token limit", 8, 256, 80)
        if st.button("Generate", type="primary"):
            m = model(name, Path(f"checkpoints/{name}.best.pt").stat().st_mtime)
            place = st.empty()
            start = time.perf_counter()
            parts = []
            for part in stream(m, tok, prompt, limit=n, temperature=t, k=k, p=p):
                parts.append(part)
                place.text(prompt + "".join(parts))
            st.caption(
                f"{len(parts) / (time.perf_counter() - start):.1f} streamed pieces/s including UI"
            )
    else:
        st.info("Offline demo · saved outputs only. Install weights for live sampling.")
    st.subheader("Saved checkpoint samples")
    for step, text in saved["samples"].items():
        st.text(f"Step {step}   /   {text}")
elif i == 3:
    s = st.text_input("Text", "Small stars twinkled in the sky.", max_chars=400)
    ids = tok.encode(s)
    st.write(f"{len(s)} characters → {len(ids)} byte BPE tokens")
    palette = ["#254783", "#523682", "#175759", "#654263"]
    st.markdown(
        "".join(
            f'<span class="chip" style="background:{palette[j % 4]}">{html.escape(tok.decode([v]))} · {v}</span>'
            for j, v in enumerate(ids)
        ),
        unsafe_allow_html=True,
    )
    st.caption(
        "Individual fragments of a multibyte character can display as replacement symbols."
    )
    if ids:
        v = st.selectbox("Inspect token", list(dict.fromkeys(ids)))
        tree = []

        def trace(n):
            if 256 <= n < tok.eod:
                a, b = tok.rules[n - 256]
                tree.append(
                    dict(
                        rank=n - 255, token=n, left=a, right=b, bytes=str(tok.table[n])
                    )
                )
                trace(a)
                trace(b)

        trace(v)
        st.write(tree or f"Single byte {v}")
        if find_spec("torch") is not None and Path("checkpoints/base.best.pt").exists():
            from src.generation import load

            vec = load().token.weight[v].detach().numpy()
            chart(go.Figure(go.Bar(y=vec)), "Base embedding", "Channel")
    st.dataframe(read("tokenizers"))
elif i == 4:
    d = 384
    sizes = {
        "Token table": 4096 * d,
        "Position table": 256 * d,
        "Six blocks": 6 * (12 * d * d + 13 * d),
        "Final norm": 2 * d,
    }
    chart(
        go.Figure(go.Bar(x=list(sizes), y=list(sizes.values()))), "Trainable parameters"
    )
    st.write(
        "IDs → token + position → [ norm → attention → add → norm → MLP → add ] × 6 → norm → tied logits"
    )
    t = st.slider("Input length", 1, 256, 48)
    stage = st.select_slider(
        "Trace a tensor",
        list(["IDs", "Embedding", "Q K V", "Attention", "MLP", "Logits"]),
    )
    st.code(
        {
            "IDs": f"[1,{t}]",
            "Embedding": f"[1,{t},384]",
            "Q K V": f"3 × [1,6,{t},64]",
            "Attention": f"[1,6,{t},{t}]",
            "MLP": f"[1,{t},1536]",
            "Logits": f"[1,{t},4096]",
        }[stage]
    )
    st.write(
        "Each residual adds a width-384 update. Attention mixes positions and the MLP transforms each position separately."
    )
    proj = read("pca")
    x, y = zip(*proj["xy"])
    chart(
        go.Figure(go.Scatter(x=x, y=y, mode="markers", text=proj["labels"])),
        "Token embeddings · PC2 vs PC1",
        "PC1",
    )
elif i == 5:
    r = read("attention")
    st.write(r["text"])
    a, b, c = st.columns(3)
    l = a.slider("Layer", 1, 6, 3)
    h = b.slider("Head", 1, 6, 2)
    labels = [f"{j} {s}" for j, s in enumerate(r["labels"])]
    q = c.selectbox("Query", labels, len(labels) - 1)
    mat = r["maps"][l - 1][h - 1]
    chart(
        go.Figure(
            go.Heatmap(z=mat, x=labels, y=labels, colorscale="Blues", zmin=0, zmax=1)
        ).update_yaxes(autorange="reversed"),
        "Causal attention · row queries, column keys",
        "Key",
        470,
    )
    chart(
        go.Figure(go.Bar(x=labels, y=mat[labels.index(q)])),
        "Probability by key for " + q,
    )
    st.caption(
        "Future keys have exactly zero mass. A high weight alone does not establish causal importance."
    )
elif i == 6:
    name = st.selectbox("Training run", names, 2)
    rows = read(name)["history"]
    line(rows, "tokens", ["train", "valid"], "Cross-entropy · nats/token")
    for y in ["ppl", "lr", "peak_MiB", "tokens_s"]:
        line(rows, "step", [y], y)
    st.dataframe(rows)
elif i == 7:
    rows = []
    for name in ["nano", "small", "matched", "large"]:
        r = read(name)
        row = r["history"][-1]
        rows.append(
            dict(
                model="base" if name == "matched" else name,
                params=r["params"],
                **row,
                approx_FLOPs=6 * r["params"] * row["tokens"],
            )
        )
    st.caption("8.192 million tokens per run · compute proxy 6 × parameters × tokens")
    line(rows, "params", ["train", "valid"], "Cross-entropy · nats/token")
    st.dataframe(rows)
    st.subheader("Approximate compute match")
    st.dataframe(read("compute"))
elif i == 8:
    rows = read("sampling")
    labels = list(dict.fromkeys(s["method"] for s in rows))
    st.caption("Saved completions · Once upon a time · seed 42")
    for j, col in enumerate(st.columns(2)):
        with col:
            choice = st.selectbox("Sampler", labels, j * 3, key=f"s{j}")
            row = next(r for r in rows if r["method"] == choice)
            st.text(row["text"])
            x, y = zip(*row["top"])
            chart(
                go.Figure(go.Bar(x=x, y=y)), "Next-token probability", height=300
            ) if not j or choice != st.session_state.s0 else st.caption(
                "Same distribution as left."
            )
    st.dataframe(
        pd.DataFrame(rows).groupby("method")[["distinct1", "repeat3", "words"]].mean()
    )
elif i == 9:
    speed = read("speed")
    f = go.Figure()
    for fast in [True, False]:
        for cache in [True, False]:
            r = [s for s in speed if s["sdpa"] == fast and s["cache"] == cache]
            f.add_scatter(
                x=[a["length"] for a in r],
                y=[a["tokens_s"] for a in r],
                name=("SDPA" if fast else "Manual") + (" + KV" if cache else ""),
            )
    chart(f, "Greedy generation · tokens/s", "Generated tokens")
    st.dataframe(pd.DataFrame(speed).drop(columns="trials"))
    st.subheader("Weight storage")
    st.caption("All variants reconstructed to FP32 for inference.")
    st.dataframe(pd.DataFrame(read("compression")).drop(columns=["sample", "trials"]))
else:
    st.markdown(Path("docs/findings.md").read_text(encoding="utf8"))
    st.dataframe(read("sweeps"))
    st.code(
        "python prepare.py\npython train.py --size base --steps 12500 --interval 250\n# See README for comparison runs before evaluation."
    )
