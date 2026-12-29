# AakanshGPT V2 | Base model cards

The release contains two independent educational English story completion models. The student specified the research objectives. Codex provided substantial assistance with implementation, running experiments, checking results and writing documentation. All model parameters were trained locally from random initialization without a pretrained text model or external generation service. This project has no affiliation with Meta.

| Property | Classic Base | Modern Base |
|---|---:|---:|
| Trainable parameters | 12,318,720 | 12,305,280 |
| Blocks / width / context | 6 / 384 / 256 | 6 / 384 / 256 |
| Query heads / KV heads | 6 / 6 | 6 / 3 |
| Positions | Learned | RoPE, base 10,000 |
| Norm / activation / FF width | LayerNorm / GELU / 1,536 | RMSNorm / SwiGLU / 1,168 |
| Linear biases | Yes | No |
| Selected training step | 12,288 | 12,288 |
| Final document PPL | 5.380 | 5.116 |
| Top-1 / top-5 | 58.23% / 84.23% | 59.22% / 84.97% |

Both models use pre-normalization, residual dropout 0.1, tied 4,096-ID byte BPE tables, causal attention and FP32 exported parameters. Each processed 100,663,296 targets in batches of 8,192 with AdamW, BF16 autocast, seed 42 and identical sampled windows. Training data was a deduplicated split of a verified [TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories) prefix. The source dataset is marked [CDLA-Sharing 1.0](https://cdla.dev/sharing-1-0/). No raw corpus is included. See the repository license for project terms.

The comparison covers 244,477 content IDs from 1,024 newly reserved stories with one trained pair. Overlap screening is approximate. Both can reproduce common phrases, produce malformed bytes, lose narrative coherence and invent details. These models lack instruction tuning, factual grounding and deployment safety evaluation. Avoid sensitive input, consequential decisions and unsupervised deployment. Use the loopback service for local learning and testing.

## Local inference

In the matching v2.0.0 checkout, download the release payloads to the ignored checkpoints/release-v2 folder and run the following commands from the root. The verifier uses the repository SHA256SUMS before copying the two .pt files. Each has config, step and model tensors only.

~~~powershell
python -m v2.verify --install checkpoints/release-v2
python -m streamlit run lab_v2.py --server.port 8502
python -m uvicorn v2.api:app --host 127.0.0.1 --port 8002
~~~

Run the servers in separate terminals. The [reproduction guide](https://github.com/neurocoderai18-source/AakanshGPT/blob/v2.0.0/v2/docs/reproduce.md) covers setup, a CPU inference example, hashes and rescoring.
