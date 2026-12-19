![AakanshGPT architecture and parameter count](figures/architecture.png)

# AakanshGPT

[![CPU tests](https://github.com/neurocoderai18-source/AakanshGPT/actions/workflows/tests.yml/badge.svg)](https://github.com/neurocoderai18-source/AakanshGPT/actions/workflows/tests.yml)  [Technical report](docs/report.pdf) · [Study in Markdown](docs/report.md) · [Reproduce](docs/reproduction.md) · [Model card](MODEL_CARD.md)

**What can a decoder learn on a laptop GPU?** Starting from random weights, Base processed **102.4 million TinyStories tokens** in **12m 30s** on an RTX 4050 Laptop GPU. Its held-out perplexity was **5.78**, compared with **27.90** for a smoothed trigram on identical BPE targets.

The project exposes byte-pair training, multi-head attention, masking, normalization, weight tying and the inference cache. PyTorch supplies tensors, autograd, AdamW and an optional optimized attention path used for the main training run. The model continues short English stories. It has no instruction tuning or conversational alignment.

![Base training and validation loss](figures/training.png)

## Read a real continuation

Same prompt and seed (42), up to 60 generated tokens. Temperature 0.8, top-K 40, top-P 0.95. Both excerpts include the prompt and end where the model run stopped.

**Step 250**

> Once upon a time, there was a little girl named Lily. She loved to play with her mom. Lily and started to take it back to play with her mom and came. She had to play with her mommy and said, but her friends, she was so happy. She had many things to be careful with her

**Step 12,500**

> Once upon a time, there was a little girl named Lily. She loved to play outside in the park. One day, she saw a big, black cat on the ground. She picked up the cat and ran to say hello. The cat was scared and ran away.
> Lily ran and ran, but the cat

The initial random output and intermediate checkpoint are preserved in the [run history](results/base.json). [Saved sampling trials](results/sampling.json) include greedy and higher-temperature failures.

## Start locally

Use Python 3.12. Run from the repository root. To explore recorded measurements without a GPU, weights or dataset, install only the dashboard dependencies.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install streamlit plotly pandas
python -m streamlit run app.py --server.address 127.0.0.1
```

![Local research dashboard](figures/dashboard.jpg)

For live inference or training, stop the dashboard and install PyTorch and the remaining dependencies. Use the CPU wheel index in place of cu128 on a CPU host. The measured configuration had about 6 GiB of GPU memory and 24 GB of system RAM. Package and checkpoint storage require several GB.

```powershell
python -m pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
python -m pytest -q
python prepare.py
python train.py --size base --steps 12500 --interval 250
python generate.py --prompt "A tiny fox" --temperature 0.8 --limit 80
python -m uvicorn api.main:app --host 127.0.0.1 --port 8000
```

Open [API documentation](http://127.0.0.1:8000/docs) for request schemas. Example in another PowerShell terminal.

```powershell
Invoke-RestMethod http://127.0.0.1:8000/generate -Method Post -ContentType application/json -Body '{"text":"A tiny fox","limit":32}'
```

Append `--resume` to the identical training command after an interruption. See [reproduction instructions](docs/reproduction.md) for the other runs, dataset fallback, timing procedure and all five API endpoints.

## Models and measurements

The first four rows each use **8.192M** processed tokens and the same schedule. The last row is the longer primary run. Train is interval-mean loss. Valid is final checkpoint loss on 32,768 targets. Both are nats/token. Test perplexity uses the best validation checkpoint. Memory is peak allocated GPU tensor memory.

| Run | Parameters | Train | Valid | Test PPL | k tok/s | Peak MiB |
|---|---:|---:|---:|---:|---:|---:|
| Nano | 1,152,128 | 3.649 | 3.566 | 36.32 | 571.3 | 564 |
| Small | 5,063,424 | 3.120 | 3.042 | 21.57 | 262.2 | 889 |
| Base short | 12,318,720 | 2.836 | 2.763 | 16.23 | 132.0 | 1306 |
| Large | 30,600,704 | 2.672 | 2.611 | 13.95 | 60.7 | 2383 |
| Base primary | 12,318,720 | 1.727 | 1.729 | 5.78 | 136.6 | 1306 |

| Size | Blocks | Width | Heads | Head width | MLP |
|---|---:|---:|---:|---:|---:|
| Nano | 3 | 128 | 4 | 32 | 512 |
| Small | 5 | 256 | 4 | 64 | 1,024 |
| Base | 6 | 384 | 6 | 64 | 1,536 |
| Large | 9 | 512 | 8 | 64 | 2,048 |

All BPE models use 256 learned positions, 4,096 IDs and a tied readout. The [model code](src/model.py) verifies the total using (vocabulary + context) × width + blocks × (12 × width² + 13 × width) + 2 × width.

![Scaling at equal token count](figures/scale.png)

At approximately 113 trillion estimated FLOPs per run (6 × parameters × training tokens), validation loss was 3.087, 3.658, 4.103 and 5.098 in ascending size order. Nano received 2,000 updates and Large only 75. The reversed ranking cannot isolate capacity from schedule length, training exposure or the approximation used for compute.

Read [three-seed context and head results](results/sweeps.json), [approximate compute matching](results/compute.json) and the [limitations](docs/findings.md). Short runs do not establish a scaling law.

## Data and evaluation

The [TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories) prefix contained 109,994 retained stories after normalized deduplication. The training split has 98,996 stories, 87,623,891 characters and 22,305,244 BPE positions. Validation and test have 5,499 documents each. Merge training used the first 8,000 shuffled training documents. Repeated sampling means the primary run saw about 4.59 training-stream equivalents. [Checksums and statistics](results/stories.json) · [character and BPE metrics](results/tokenizers.json) · [Tiny Shakespeare character run](results/shakespeare.json)

![Two actual attention heads with the future masked](figures/attention.png)

![Attention explorer](figures/dashboard-attention.jpg)

Attention weights describe one input’s routing. Values, projections and other paths also contribute. The [overlap check](results/overlap.json) searches continuations against training documents. Its small sample cannot rule out memorization.

## Caching and storage

For 224 generated tokens after 16 input IDs, optimized attention with KV caching measured **239.5 tokens/s**, compared with **327.3** for full recomputation. Caching slowed this workload. These are medians over three warmed, synchronized GPU trials. After the context fills the implementation rebuilds the window to keep absolute positions correct. [Timing data](results/speed.json)

![Cache and attention benchmark](figures/inference.png)

This experiment extends the question behind BitShrink to a language model. How much quality survives a smaller file? Every variant below was restored to FP32. Validation here uses 131,072 targets. Agreement is top-1 prediction agreement with FP32. Throughput uses 96 greedy output steps, including the first prediction. Runtime noise cannot be interpreted as native low-bit acceleration.

| Storage | MB | Ratio | Valid | Test PPL | Agreement | Tokens/s |
|---|---:|---:|---:|---:|---:|---:|
| FP32 | 49.30 | 1.00× | 1.744 | 5.776 | 100.00% | 228.8 |
| FP16 | 24.66 | 2.00× | 1.744 | 5.776 | 99.98% | 251.2 |
| INT8 | 12.54 | 3.93× | 1.744 | 5.776 | 99.39% | 249.8 |
| INT4 | 6.40 | 7.71× | 1.784 | 6.016 | 89.31% | 246.2 |

## Repository guide

- [Model and tokenizer](src) · [trainer](train.py) · [generation](generate.py)
- [Sweeps](ablations.py) · [statistical baselines](baselines.py) · [evaluation](evaluate.py)
- [Lab](app.py) · [FastAPI](api/main.py) · [tests](tests) · [visualization code](visuals.py)
- [Raw measurements](results) · [PNG and SVG gallery](figures) · [report and references](docs/report.md)

## Attribution and scope

Aakansh defined the project requirements. OpenAI Codex implemented the software, executed training and experiments, created the visualizations and drafted the documentation. The study is an AI-assisted learning project. Generated continuations come from the local checkpoints. Credit to the TinyStories authors, Andrej Karpathy for the Shakespeare extract, the PyTorch community and the researchers cited in the report. Dataset terms are separate from the [repository notice](LICENSE).
