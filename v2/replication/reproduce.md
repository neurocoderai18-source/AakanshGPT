# Reproduce V2.1

Run commands at the root of a fresh checkout in PowerShell. Keep a separate checkout for new training because each script updates its own result files.

## Inspect saved results

```powershell
git clone --branch v2.1.0 https://github.com/neurocoderai18-source/AakanshGPT.git
Set-Location AakanshGPT
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install streamlit plotly pandas
python -m v2.check_lab
python -m streamlit run lab_v2.py --server.address 127.0.0.1 --server.port 8502
```

The overview compares both endpoints, plots training histories and shows all 56 prompts for each of nine models. The remaining views preserve the original V2.0 study. [V2.0 setup](../docs/reproduce.md) describes the separate two-model API and live demonstration.

## Generate locally

Use the CPU wheel below or substitute cu128 for a compatible CUDA machine. Download a single model with GitHub CLI or save xl.pt from the [release](https://github.com/neurocoderai18-source/AakanshGPT/releases/tag/v2.1.0) in checkpoints/demo21.

```powershell
python -m pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cpu
gh release download v2.1.0 --pattern xl.pt --dir checkpoints/demo21
python -m v2.replication.release checkpoints/demo21 --model xl --prompt "Once upon a time"
```

The CLI checks the downloaded file and tracked tokenizer against [SHA256SUMS](SHA256SUMS) before loading. Use the matching release checkout. Add `--device cuda` for GPU inference. Substitute any model stem from [config.json](config.json). Each .pt contains FP32 weights, configuration and the final step. Generation samples up to 64 tokens with seed 42, temperature 0.8, top-k 40 and top-p 0.95. Device differences can change output. The saved comparison uses common random draws in [samples.py](../samples.py).

## Verify all models and repeat scoring

```powershell
python -m pip install -r requirements.txt
python -m pytest -q
gh release download v2.1.0 --dir checkpoints/release21
python -m v2.replication.release checkpoints/release21
python -c "from prepare import ROOT,prepare; ROOT.mkdir(exist_ok=True); prepare('stories')"
python -m v2.corpus
python -m v2.replication.holdout
python -m v2.replication.release checkpoints/release21 --rescore
```

Verification checks all 13 payload digests against the checkout. Rescoring uses both sets and requires mean loss within 0.0001 nats per token. It can take a while on CPU. See [corpus preparation](../docs/reproduce.md) for the pinned TinyStories prefix, required byte ranges and network fallbacks. The confirmation script checks the [manifest](results/confirmation.json). Raw stories stay local.

## Repeat training

Use the CUDA wheel, a BF16-capable GPU and several GB of free disk space. Start with the same prepared data, then run the following in a separate training checkout. Allow several hours. The first command recreates three V2.0 baselines and the XL pilot, including optimizer and random number state. In the original workspace those files were retained from V2.0.

```powershell
python -u -m v2.train principal extend-large flagship
python -u -m v2.replication.queue
python -u -m v2.replication.evaluate --rerun
python -m v2.replication.report
```

The queue copies the 256-step XL state into checkpoints/v21 and continues the original schedule. It trains the new Base pairs and Modern Large in separate processes. Restart the same queue after interruption. It checks the schedule and resumes from the latest saved evaluation. Keep both the .pt and .resume.pt files. Release weights lack optimizer state.

The evaluator validates all nine histories and regenerates window-order hashes. It scores the final and development-selected states separately and saves final-step inference files under .work/v21/release. The original evaluation without `--rerun` also checks the three historical selected losses against the archived scores. Use `--rerun` for independent fits because GPU kernels and hardware may affect training. The report uses CUDA measurements. Rebuilt figures and documents go into v2/replication. The [protocol](protocol.md) defines the primary comparison.
