# Reproducing the study

Use a new checkout for reproduction. Training writes logs under results and refuses to overwrite an existing latest checkpoint. Copy any measurements you want to keep first. Run commands from the repository root in PowerShell.

## Environment

The isolated environment used a copy of the existing CUDA-enabled PyTorch package. During setup, the initial runs used private copies of numeric dependencies including NumPy 2.5.1. The completed environment used NumPy 2.5.5 for tests and the compute sweep. The measured host used CPython 3.12.10, Windows, a Ryzen 7 7435HS, about 24 GB RAM, an RTX 4050 Laptop GPU with 6,140 MiB reported by PyTorch and driver 591.66. PyTorch 2.9.1+cu128 supported BF16. The benchmark machine had no hardware tuning. Allow several GB for packages and checkpoints. CPU inference and the test suite need no GPU.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
python -m pytest -q
```

For CPU use replace cu128 with cpu. To browse the saved dashboard without torch install streamlit, plotly and pandas only. No model or dataset download is needed for saved views.

## Inputs and integrity

```powershell
python prepare.py
python benchmark.py
```

The second command is a CUDA-only synthetic timing probe. The preparer checks the exact first 100,000,000 bytes of the pinned [TinyStories file](https://huggingface.co/datasets/roneneldan/TinyStories) and all 1,115,394 bytes of the [Tiny Shakespeare file](https://github.com/karpathy/char-rnn/blob/master/data/tinyshakespeare/input.txt). It can use local data/stories.txt and data/shakespeare.txt with the same digests. If raw GitHub access fails, download the latter in PowerShell 7.4+ with `gh api -H 'Accept: application/vnd.github.raw+json' repos/karpathy/char-rnn/contents/data/tinyshakespeare/input.txt > data/shakespeare.txt`. The observed Git blob is 7dcb3a2d4cc3b48b6283dd46870bfeb78f88aac9.

TinyStories is marked [CDLA-Sharing 1.0](https://cdla.dev/sharing-1-0/). Tiny Shakespeare is an educational extract of historical public-domain plays. The char-rnn repository does not supply a separate clear license for the compilation. Both sources remain external. Check local rights before redistributing any extracts. The saved merge ranks are a learned tokenizer artifact.

Compare the six story stream digests against [the manifest](../results/stories.json) in the original checkout. The input prefix is frozen and excludes any incomplete last document. A seeded shuffle after case- and whitespace-normalized document deduplication assigns 5% each to validation and test (rounded down). Shakespeare uses blank-line passages. Training text alone supplies up to 8,000 documents for the tokenizer fit. A character model reserves byte fallback IDs for unseen characters. EOD separates packed documents without resetting attention. Memory maps stage int32 tensors on the selected device. Reduce the source sample only in a new experiment with updated verification metadata.

## Experiments

```powershell
python train.py --size nano
python train.py --size base --steps 12500 --interval 250
python train.py --size small
python ablations.py
python compute.py
python baselines.py
python evaluate.py
python visuals.py
```

The compute script runs a separate comparison with training steps inversely proportional to parameter count, using a 6 × parameters × tokens estimate. The sweep script includes the separate short Base run, three seeds per factor setting, two character runs and Large. The count baselines are CPU workloads. The evaluation script expects all trained checkpoints, restores FP32 weights and writes JSON, including per-trial timings. The static report describes the recorded runs. Rewriting JSON will not update its prose.

The trainer uses one command for all model sizes. Examples of a clean interruption test and a real Base recovery follow.

```powershell
python train.py --name recovery --steps 100 --interval 10 --stop 50
python train.py --name recovery --steps 100 --interval 10 --resume
python train.py --size base --steps 12500 --interval 250 --resume
```

The last command requires checkpoints/base.pt. It returns immediately if the run is complete. A best-only inference file cannot resume training. Keep data, tokenizer, environment, batch and schedule fixed. Seeds control sampling but GPU results may vary. Exact CPU continuation is covered by the tests. After an interruption in the sweep use the same name, seed, context, head count, steps and interval with train.py and --resume.

## Local tools

```powershell
python generate.py --model base --prompt "The small fox" --temperature 0.8 --k 40 --p 0.95 --limit 100 --seed 42
python -m streamlit run app.py --server.address 127.0.0.1
python -m uvicorn api.main:app --host 127.0.0.1 --port 8000
```

Run the two servers in separate terminals. Run `python test_dashboard.py` separately to check all ten saved views and any available live generation. Open [Lab](http://127.0.0.1:8501) or [API docs](http://127.0.0.1:8000/docs). Set AAKANSH_MODEL to a local BPE run name to change the API model. Live generation requires checkpoints/base.best.pt and data/bpe.json. Use a trained checkpoint only with its matching vocabulary.

```powershell
Invoke-RestMethod http://127.0.0.1:8000/health
Invoke-RestMethod http://127.0.0.1:8000/model-info
Invoke-RestMethod http://127.0.0.1:8000/tokenize -Method Post -ContentType application/json -Body '{"text":"A fox"}'
Invoke-RestMethod http://127.0.0.1:8000/decode -Method Post -ContentType application/json -Body '{"ids":[65]}'
Invoke-RestMethod http://127.0.0.1:8000/generate -Method Post -ContentType application/json -Body '{"text":"A fox","temperature":0.7,"limit":48,"seed":42}'
```

The local API limits prompts to 1,024 characters, generation to 256 tokens and decoding to 4,096 IDs. Invalid settings return HTTP 422. Missing model resources return 503. It has no public-service authentication or abuse prevention.
