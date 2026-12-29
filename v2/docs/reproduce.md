# Reproducing AakanshGPT V2

Run from the root of a new checkout. The code uses project-relative files. Keep one checkout unchanged for reference and use a separate one for reruns. Training, studies and plots update their namesake files. The published report stays fixed.

## Saved dashboard

```powershell
git clone --branch v2.0.0 https://github.com/neurocoderai18-source/AakanshGPT.git
Set-Location AakanshGPT
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install streamlit plotly pandas
python -m v2.check_lab
python -m streamlit run lab_v2.py --server.address 127.0.0.1 --server.port 8502
```

The 16 saved views use recorded outputs. The live comparison activates when torch and both weights are present. The original lab still uses app.py. Use separate terminals for long-lived servers.

## Local inference and verification

For a CPU-only setup replace cu128 with cpu. The measured environment used Windows, Python 3.12.10, PyTorch 2.9.1+cu128 and an RTX 4050 Laptop GPU with about 6 GiB dedicated memory. See [dependencies](../../requirements.txt). GPU throughput is machine-specific.

```powershell
python -m pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
python -m pytest -q
gh release download v2.0.0 --dir checkpoints/release-v2
python -m v2.verify --install checkpoints/release-v2
python -m v2.check_lab
python -m uvicorn v2.api:app --host 127.0.0.1 --port 8002
```

The [GitHub release](https://github.com/neurocoderai18-source/AakanshGPT/releases/tag/v2.0.0) also supports manual downloads. Place all files in checkpoints/release-v2. The installer compares both .pt files, the tokenizer, config and model card against the [manifest](../SHA256SUMS) in the checkout. It verifies the tracked tokenizer too. Use only trusted downloads. Check one file manually with `Get-FileHash checkpoints/release-v2/base_modern.pt -Algorithm SHA256`.

In another terminal, request deterministic generation or inspect [the schema](http://127.0.0.1:8002/docs). V1 routes use the V1 local files. GET /v2/models reports installation, config, selected step, parameter count and seed. POST /v2/generate accepts model values both, base_classic or base_modern and a nonempty text up to 1,024 characters. Optional fields are limit (1–256), seed (unsigned 32-bit), temperature (0–2), k (0–4,096), p (0–1, exclusive at zero), penalty (1–2) and cached (boolean). Output keys are model names, each containing continuation and first, the top eight post-filter candidate IDs with token strings and probabilities. A long prompt uses its last 256 IDs. Missing files give HTTP 503. Invalid fields give 422.

```powershell
Invoke-RestMethod http://127.0.0.1:8002/v2/models
$body = @{text='Once upon a time'; model='both'; temperature=0; limit=32} | ConvertTo-Json
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8002/v2/generate -Body $body -ContentType application/json
```

For direct Python inference, this uses the selected checkpoint and the vocabulary shipped in Git.

```python
from src.tokenizer import Tokenizer
from src.generation import stream
from v2.train import load

tok = Tokenizer.load("results/bpe.json")
model = load("base_modern", "cpu")
prompt = "Once upon a time"
print(prompt + "".join(stream(model, tok, prompt, limit=48, temperature=0)))
```

## Corpus and independent Base rescoring

Allow several GB of free space for dependencies, training states and snapshots. Use a little-endian host. The original loader verifies the pinned first 100,000,000 bytes of [TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories), drops the incomplete last document and deduplicates before shuffling. SHA-256 must match the pinned sources. See [the V1 guide](../../docs/reproduction.md) for network fallbacks. Build just the historical story streams if the drama source is unavailable.

```powershell
python -c "from prepare import ROOT,prepare; ROOT.mkdir(exist_ok=True); prepare('stories')"
python -m v2.corpus
python -m v2.verify --rescore
```

The second command needs the first 153,600,000 source bytes. It reads data/stories.txt or downloads a verified range to data/v2/prefix.txt. Compare [the manifest](../results/corpus.json) before scoring. On CPU the last command may take several minutes. It checks mean loss against the recorded scores within 0.0001 nats. No other trained files are needed for the Base pair.

## Reproduce all V2 experiments

Use a clean training checkout without installed V2 weights to avoid overwriting local files. Install dependencies first. For the historical bridge, download the V1 Base release to checkpoints. The expected SHA-256 of base.best.pt is c4545db998030347dfcc1d54a8a5ff5ec3a7cee9a88d68ac6dc0ef7b0119aea7. V2 training never initializes from it. The local historical audit needs all original private V1 intermediate files, so a fresh checkout can instead inspect [its output](../results/audit.json) and run the bridge with the public V1 Base.

```powershell
gh release download v1.0.0 --pattern base.best.pt --dir checkpoints
Get-FileHash checkpoints/base.best.pt -Algorithm SHA256
python prepare.py
python -m v2.corpus
python -m v2.probe --native
python -m v2.probe
python -u -m v2.train pilot principal ablation scale student context flagship
python -u -m v2.train extend-large controls
python -u -m v2.study
python -m v2.figures
python -m pytest -q
```

Training and device profiling were measured on CUDA with BF16 support. Full study includes a CUDA Graph diagnostic. If your backend cannot capture the trace, run the other modules individually as listed in [study.py](../study.py) and record the limitation. Avoid other heavy GPU jobs during timings. Drama evaluation uses the original verified Tiny Shakespeare file from prepare.py. The overall tests include released evidence checks, so run on the original checkout first. A new machine can produce different training curves and speed ratios.

The original order of work was the [primary protocol](protocol.md), followed by the [extensions](extensions.md). The combined command reproduces the final design. The conditioned secondary questions were not part of the primary test. Random floating-point order, thermal state and backend versions can affect measured outcomes. Figures are regenerated from actual JSON. Narrative text describes the released snapshot only. Run `python -m v2.report` on the untouched release results to rebuild that snapshot in Markdown and PDF. It includes fixed interpretations and checks for the original run count.

## Interrupted jobs and longer schedules

Rerun the same training command from the same checkout. A matching checkpoints/v2/NAME.resume.pt restores AdamW, RNG, elapsed progress and weights. The last validation boundary is durable. Work since that boundary may repeat. The code checks the saved schedule and planned ordering and refuses a mismatched spec. Model files named NAME.pt contain validation-selected weights. Exact milestone snapshots have a step suffix.

For interrupted evaluations use individual modules, e.g. `python -m v2.metrics`. Use `python -m v2.study --resume` only if the result directory began without published stage outputs. It uses existing completion files as markers and cannot distinguish old published outputs from a new local run.

For new research, preserve the original histories and selected checkpoints in a separate working copy first. `python -m v2.train extend-scale` continues the short Nano, Small and Large schedules to 100,663,296 targets. `python -m v2.train extend-xl` continues the existing XL trial toward 251,658,240 total targets. Extra time at the observed XL rate is about 146 minutes. The released inference files cannot restore an optimizer. Recreate the training states locally first. For a distinct 503,316,480-target schedule, use a fresh name in a separate study directory.

```powershell
python -c "from v2.train import fit; fit('xl_500','xl','modern',steps=61440,context=512,interval=512)"
```

Extending changes what the selected weights and terminal logs mean. Keep the original snapshot for matched results and update the analysis explicitly for any new horizon.
