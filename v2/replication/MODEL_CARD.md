# AakanshGPT V2.1 model card

Nine decoder-only language models trained from random initialization for educational comparisons of English story completion. Training uses TinyStories, a 4,096-entry byte BPE vocabulary, BF16 autocast and AdamW. Each file is named after the model below with a .pt suffix. All files contain final-step FP32 weights, config and step. Optimizer states stay private.

## Confirmation scores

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

The test covers 239,132 content tokens in 1,024 stories. Perplexity is exp(mean token negative log likelihood). Top-1 is next-token accuracy. Base runs pair seeds 42, 71 and 113. Both Large models and XL use seed 42. Modern combines RoPE, RMSNorm, SwiGLU, grouped-query attention and bias removal. Classic uses learned positions, LayerNorm, GELU and multi-head attention.

## Intended use and risks

Use for local inference, teaching and reproducible experiments. These models can repeat phrases, invent details and produce biased or inappropriate text. They have no instruction tuning, human preference validation or safety certification. Avoid relying on them for advice or unsupervised interactions with children. Results on synthetic stories do not establish general reasoning or real-world accuracy.

## Inference

From a matching v2.1.0 checkout with Python 3.12 and GitHub CLI, run the following. The loader checks the model and tracked tokenizer against the checkout manifest before generation.

~~~powershell
python -m pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cpu
gh release download v2.1.0 --pattern xl.pt --dir checkpoints/demo21
python -m v2.replication.release checkpoints/demo21 --model xl --prompt "Once upon a time"
~~~

[Setup and verification](https://github.com/neurocoderai18-source/AakanshGPT/blob/v2.1.0/v2/replication/reproduce.md) · [TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories) · [Project terms](https://github.com/neurocoderai18-source/AakanshGPT/blob/v2.1.0/LICENSE)

Aakansh specified the objectives. OpenAI Codex assisted substantially with design, implementation, training, analysis and documentation.
