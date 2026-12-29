![AakanshGPT V2 query routing](v2/figures/banner.png)

# AakanshGPT

[![CPU tests and dashboard](https://github.com/neurocoderai18-source/AakanshGPT/actions/workflows/tests.yml/badge.svg)](https://github.com/neurocoderai18-source/AakanshGPT/actions/workflows/tests.yml) · [Download V2.1](https://github.com/neurocoderai18-source/AakanshGPT/releases/tag/v2.1.0) · [Report PDF](v2/replication/report.pdf) · [Study](v2/replication/report.md) · [Reproduce](v2/replication/reproduce.md) · [Model card](v2/replication/MODEL_CARD.md)

Across three matched Base pairs, Modern lowered perplexity in **3 of 3** runs on 1,024 new TinyStories stories. Mean perplexity was **5.309 for Classic** and **5.044 for Modern**. Modern took 1.39× as long to train on this RTX 4050 laptop.

At 251.66 million targets, Classic Large scored **4.389**, Modern Large **4.423** and Modern XL **4.421**. Lower is better. Large uses one matched seed. XL also changes training context and data windows.

![Base perplexity and training time by seed](v2/replication/figures/base.png)

Modern minus Classic averaged -0.05118 nats per token at Base. The 95% paired t interval across seeds was [-0.05981, -0.04255]. Three seeds give limited evidence about future runs. [Paired results](v2/replication/results/comparison.json) · [Protocol](v2/replication/protocol.md)

## Final checkpoints on the confirmation set

| Model | Parameters | Context | Training targets | PPL | Top-1 |
|---|---:|---:|---:|---:|---:|
| base_classic_42 | 12,318,720 | 256 | 100,663,296 | 5.3095 | 58.64% |
| base_modern_42 | 12,305,280 | 256 | 100,663,296 | 5.0556 | 59.51% |
| base_classic_71 | 12,318,720 | 256 | 100,663,296 | 5.3066 | 58.65% |
| base_modern_71 | 12,305,280 | 256 | 100,663,296 | 5.0510 | 59.57% |
| base_classic_113 | 12,318,720 | 256 | 100,663,296 | 5.3117 | 58.62% |
| base_modern_113 | 12,305,280 | 256 | 100,663,296 | 5.0265 | 59.56% |
| large_classic | 30,600,704 | 256 | 251,658,240 | 4.3888 | 62.23% |
| large_modern | 30,639,616 | 256 | 251,658,240 | 4.4228 | 62.30% |
| xl | 50,481,216 | 512 | 251,658,240 | 4.4206 | 62.83% |

XL continued from step 256 to 30,720. The [full scores](v2/replication/results/scores.json) include both the last step and lowest development loss checkpoint on both test sets. The [training ledger](v2/replication/results/ledger.json) counts 903,872,512 additional targets and 1,474,297,856 cumulative V2 targets across 50 fits.

![Large and XL development curves](v2/replication/figures/curves.png)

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

## Generate with XL

From this checkout with GitHub CLI, download only XL and run the checksum-verified CPU demo.

~~~powershell
python -m pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cpu
gh release download v2.1.0 --pattern xl.pt --dir checkpoints/demo21
python -m v2.replication.release checkpoints/demo21 --model xl --prompt "Once upon a time"
~~~

[All model configurations](v2/replication/config.json) · [Verification and training](v2/replication/reproduce.md) · [Checksums](v2/replication/SHA256SUMS) · [XL outputs](v2/replication/results/samples_xl.json)

## Earlier studies

[V2.0](README_V2.md) covers the original Base pair, scaling, ablations, inference, compression and distillation. Its [API and live generation instructions](v2/docs/reproduce.md) use the original seed 42 weights. [V1](README_V1.md) preserves the first experiments.

## Limitations and authorship

Independent student technical work without peer review or Meta affiliation. Aakansh specified the objectives. OpenAI Codex provided substantial assistance with design, implementation, execution, testing, analysis and writing. The models learn synthetic English stories, can repeat training phrases and have no instruction tuning, factual guarantees or deployment safety evaluation. No human preference study was conducted. Timing is specific to this GPU and software stack.

The project builds on [Attention Is All You Need](https://arxiv.org/abs/1706.03762), [RoFormer](https://arxiv.org/abs/2104.09864), [RMSNorm](https://arxiv.org/abs/1910.07467), [GLU variants](https://arxiv.org/abs/2002.05202), [GQA](https://arxiv.org/abs/2305.13245) and [TinyStories](https://arxiv.org/abs/2305.07759). See the [full references](v2/docs/report.md#references) and [project terms](LICENSE).
