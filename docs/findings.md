### What changed with training?
Base reached **5.78 test perplexity** on the first 131,072 BPE targets of the test split. A smoothed trigram reached 27.90 on the same targets. The primary run processed 102.4M tokens drawn with replacement from 22.31M training positions.

### Controlled comparisons
At 8.192M tokens each, validation loss was 3.566, 3.042, 2.763, 2.611 for Nano, Small, Base and Large. A separate 300-update Nano sweep found lower mean validation loss at 64 positions (4.254) than at 256 (4.332). The number of windows per update changed. At fixed width, head-count effects were smaller than seed variability.

The BPE and character Nano runs gave 1.320 and 2.741 bits per UTF-8 byte on the same 200 stories. Equal token counts give different amounts of source text. The character sample contains misspellings such as “gickeded”.

At approximately 113 trillion estimated FLOPs per run (6 × parameters × training tokens), validation loss was 3.087, 3.658, 4.103 and 5.098 in ascending size order. Nano received 2,000 updates and Large only 75. The reversed ranking cannot isolate capacity from schedule length, training exposure or the approximation used for compute.

### Inference
At 224 generated tokens, the optimized cache gave 239.5 tokens/s versus 327.3 without it. INT4 reduced stored bytes by 7.71× but raised perplexity to 6.02. Packed weights were restored to FP32.

### Limitations and failures
The initial raw Shakespeare download failed and was recovered through GitHub’s file API. The model repeats phrases, leaves sentences unfinished and has no factuality objective. Only the short head and context sweeps used three training seeds. Training data are synthetic and evaluation covers a prefix. No human quality assessment, native integer kernels or convergence claim.

### Reproduction
Run the data preparer, training, ablations, baselines, evaluation and visualizations in sequence. Exact commands and data hashes are in docs/reproduction.md and results/stories.json.