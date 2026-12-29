![AakanshGPT V2 query routing](v2/figures/banner.png)

# AakanshGPT

[![CPU tests and offline dashboard](https://github.com/neurocoderai18-source/AakanshGPT/actions/workflows/tests.yml/badge.svg)](https://github.com/neurocoderai18-source/AakanshGPT/actions/workflows/tests.yml) · [Report PDF](v2/docs/report.pdf) · [Markdown study](v2/docs/report.md) · [Reproduction](v2/docs/reproduce.md) · [Trained models](https://github.com/neurocoderai18-source/AakanshGPT/releases/tag/v2.0.0) · [V1 archive](README_V1.md)

**What does a modern decoder buy at 12 million parameters?** On one RTX 4050 laptop, Modern cut held-out perplexity by **4.91%** and took **48.3% longer to train**. Classic and Modern started from random weights and processed the same 100,663,296 TinyStories targets in the same order. No pretrained text models or external generation APIs were used.

| Measured result | Classic Base | Modern Base |
|---|---:|---:|
| Trainable parameters | 12,318,720 | 12,305,280 |
| Test perplexity | 5.380 | **5.116** |
| Top-1 next ID | 58.23% | **59.22%** |
| Bits per UTF-8 byte | 0.6212 | **0.6026** |
| Training time | **12m 35s** | 18m 40s |
| Training targets/s | **133,243** | 89,866 |
| Peak allocation | **1,491 MiB** | 1,896 MiB |
| FP32 KV at 256 positions, batch 1 | 4.50 MiB | **2.25 MiB** |

On 1,024 reserved stories, Modern reduced loss by 0.05035 nats per ID. The [paired 95% bootstrap interval](v2/results/paired.json) for Modern minus Classic was [−0.05374, −0.04701]. This measures document sampling for **one training seed**. [Raw histories](v2/results) · [Per-story losses](v2/results/document_losses.json) · [Evaluation](v2/metrics.py)

## Explore the lab

Saved comparisons, probabilities, attention maps and all 56 prompts work without model files or a GPU. Run these commands in PowerShell with Python 3.12. See [setup and API examples](v2/docs/reproduce.md) for the full workflow.

```powershell
git clone https://github.com/neurocoderai18-source/AakanshGPT.git
Set-Location AakanshGPT
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install streamlit plotly pandas
python -m streamlit run lab_v2.py --server.port 8502
```

To enable live side-by-side generation, stop the saved lab first or use another terminal with the same environment. The CLI download includes [Classic](https://github.com/neurocoderai18-source/AakanshGPT/releases/download/v2.0.0/base_classic.pt), [Modern](https://github.com/neurocoderai18-source/AakanshGPT/releases/download/v2.0.0/base_modern.pt), [BPE](https://github.com/neurocoderai18-source/AakanshGPT/releases/download/v2.0.0/bpe.json), [config](v2/config.json), [model cards](v2/MODEL_CARD.md) and [checksums](v2/SHA256SUMS).

```powershell
python -m pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
gh release download v2.0.0 --dir checkpoints/release-v2
python -m v2.verify --install checkpoints/release-v2
python -m pytest -q
python -m v2.check_lab
python -m streamlit run lab_v2.py --server.port 8502
```

Start the [local API](http://127.0.0.1:8002/docs) separately with `python -m uvicorn v2.api:app --host 127.0.0.1 --port 8002`. The V1 app and API remain available through `app.py` and `api.main:app`.

## Two architectures, one data order

![Classic decoder diagram](v2/figures/classic.png)
![Modern decoder diagram](v2/figures/modern.png)

Both are six-block pre-normalized decoders with width 384, six query heads and tied weights. Modern drops projection biases, rotates queries and keys, uses RMSNorm and a gated SiLU branch, and stores three KV heads. Hidden width compensates for parameter changes. [Source](v2/model.py) · [Derivations and parameter counts](v2/docs/report.md) · [Geometry grid](v2/results/probe.json)

![Matched training curves](v2/figures/learning.png)

## Scaling and ablations

| Classic model | Parameters | Dev nats at 10,485,760 targets |
|---|---:|---:|
| Nano | 1,152,128 | 3.155 |
| Small | 5,063,424 | 2.693 |
| Base | 12,318,720 | 2.485 |
| Large | 30,600,704 | 2.387 |

![Parameter efficiency](v2/figures/parameters.png)

The separate [long Large run](v2/results/long_large.json) completed 251,658,240 targets and scored 4.458 selected-checkpoint PPL. [Modern XL](v2/results/xl.json) trained 50,481,216 parameters for 2,097,152 targets and scored 29.696. XL is a feasibility trial with an unfinished longer schedule. Its unequal budget precludes a size ranking. [All scaling milestones](v2/results/scaling.json)

![Classic Large learning history](v2/figures/large.png)

![Ablation effects](v2/figures/ablation.png)

Eight [Nano variants](v2/results/ablation.json) ran for 2.10M targets each at three seeds. RoPE alone lowered paired development loss by 0.155 nats on average. RMSNorm and SwiGLU alone raised it. At fixed feedforward width, GQA changed loss by −0.0007 ± 0.0137 nats with different signs across seeds. The error bars are sample SD across seeds. Short horizons and feedforward width compensation limit causal conclusions.

## Inference and storage

| Classic Base at 256 IDs | Full | Masked dynamic | Mask-free dynamic | Static |
|---|---:|---:|---:|---:|
| Batch 1, targets/s | 296 | 214 | 266 | 259 |
| Batch 4, targets/s | 850 | 899 | 1,129 | 1,075 |

![Cache relative throughput](v2/figures/cache.png)

The [old benchmark replay](v2/results/replay.json) again found slower cached generation. Eight Classic decode steps built 48 redundant triangular masks in the legacy control. Removing them helped but recomputation still won at batch one. Batch four changed the outcome. These are fixed-continuation CUDA measurements with five trials per setting. In a separate [CUDA Graph diagnostic](v2/results/launch.json), replay changed the ordering at batch one. At 256 IDs the dynamic Classic path reached 1,529 forced targets/s versus 666 for full replay. Both exclude capture time and interactive sampling.

[Raw trials](v2/results/cache.json) · [Dispatch counts](v2/results/profile.json) · [Benchmark methods](v2/docs/benchmarks.md)

- Group INT4 reduced the Modern file size by 7.07×. Restoring to FP32 raised PPL to 5.233. [Compression results](v2/results/compression.json) measure storage and runtime separately.
- [Distillation](v2/results/paired.json) cost 2.41× the hard-label training time and gave an inconclusive paired difference. The teacher was the trained Modern Base.
- The [1,024-position probe](v2/results/long_context.json) scored 25% on four-way zero-shot recall. Input support alone cannot establish reasoning.

## First fixed prompt

The shared prompt was **Once upon a time**. These are literal beginnings of the first logged continuations. No example was selected for quality.

**Classic** · “there was a girl named Anna.”

**Modern** · “there was a little girl called Jane.”

[All Classic outputs](v2/results/samples_base_classic.json) · [All Modern outputs](v2/results/samples_base_modern.json) · [Prompt suite](v2/prompts.json) · [Overlap scan](v2/results/overlap.json)

## V1 and V2

| Study | Training runs | Processed targets | Evaluation |
|---|---:|---:|---|
| [V1](https://github.com/neurocoderai18-source/AakanshGPT/releases/tag/v1.0.0) | 29 | 218,046,464 | 131,072 packed targets, Base PPL 5.776 |
| V2 | 45 | 570,425,344 | 244,477 document content targets, Classic 5.380 and Modern 5.116 |

The [V1 audit](v2/results/audit.json) preserved the original results. Rescoring V1 Base on the new documents gave [5.365](v2/results/bridge.json). Use that figure when comparing the same targets. Repeated designs count toward compute, not independent evidence.

## Reproduce the research

Follow the [full instructions](v2/docs/reproduce.md) in a new training checkout. Use CUDA PyTorch instead of the CPU wheel above. The V1 release is needed only for the historical bridge and profiling. The primary protocol and [exploratory controls](v2/docs/extensions.md) are recorded separately.

```powershell
gh release download v1.0.0 --pattern base.best.pt --dir checkpoints
python prepare.py
python -m v2.corpus
python -m v2.probe --native
python -m v2.probe
python -u -m v2.train pilot principal ablation scale student context flagship extend-large controls
python -u -m v2.study
python -m v2.figures
```

[Protocol](v2/docs/protocol.md) · [Corpus digests](v2/results/corpus.json) · [Full run ledger](v2/results/totals.json) · [Training implementation](v2/train.py) · [Figures](v2/figures)

## Limitations and authorship

Independent student technical work without peer review or Meta affiliation. Aakansh specified the objectives. OpenAI Codex provided substantial assistance with design, implementation, execution, testing, analysis and writing. The models learn synthetic English stories, can repeat training phrases and have no instruction tuning, factual guarantees or deployment safety evaluation. No human preference study was conducted. Timing is specific to this GPU and software stack.

The project builds on [Attention Is All You Need](https://arxiv.org/abs/1706.03762), [RoFormer](https://arxiv.org/abs/2104.09864), [RMSNorm](https://arxiv.org/abs/1910.07467), [GLU variants](https://arxiv.org/abs/2002.05202), [GQA](https://arxiv.org/abs/2305.13245) and [TinyStories](https://arxiv.org/abs/2305.07759). See the [full references](v2/docs/report.md#references) and [project terms](LICENSE).
