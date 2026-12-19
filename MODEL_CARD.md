# AakanshGPT Base

**Intended use** · Local educational story completion, inspection of decoder mechanics and small-scale experiments. Aakansh specified the project and Codex implemented and executed it. The model has no instruction tuning, safety fine-tuning or retrieval.

**Architecture** · 12,318,720 parameters, six pre-norm blocks, six 64-wide heads, learned 256-token positions, a tied 4,096-ID byte BPE table, GELU and dropout. Training used BF16 autocast on one RTX 4050 Laptop GPU with seed 42, cosine decay and AdamW.

**Data** · A verified prefix of [TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories), synthetic English stories distributed under [CDLA-Sharing 1.0](https://cdla.dev/sharing-1-0/). The tokenizer fit used 8,000 training documents. The model drew 102,400,000 targets with replacement from 22,305,244 training positions. Shakespeare is a separate experiment.

**Evaluation** · Best validation step 12,500, loss 1.7288 on 32,768 BPE targets. FP32 held-out perplexity 5.776 on 131,072 test targets. The prefix evaluation, narrow domain and shared templates limit generalization. No independent human ratings or broad benchmarks.

**Risks** · May repeat phrases, invent details, emit malformed text or reflect synthetic biases. The overlap study is limited to one prompt and 35 outputs. Do not rely on it for factual advice, consequential decisions, unsupervised child-facing deployment or privacy-sensitive text. The API is meant for localhost.

**Availability** · The repository includes source, trained merge ranks, logged outputs and measurements. See the [reproduction guide](docs/reproduction.md) for local checkpoint creation. Load only trusted, matching weights and tokenizer files.
