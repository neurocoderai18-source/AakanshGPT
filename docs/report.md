# AakanshGPT: An Experimental Study of Small-Scale Autoregressive Transformers on Consumer Hardware

Aakansh · Independent student technical report · AI-assisted implementation and writing

### Abstract

Can a small decoder learn useful next-token statistics on one laptop GPU? Across 102.4 million processed training tokens, a 12,318,720-parameter model reached 1.729 validation loss and 5.78 held-out BPE perplexity. The training loop took 12.50 minutes. Short matched-budget experiments separate the effect of model size from the longer primary run.

### Research questions

How do width and depth affect predictive accuracy at a fixed token budget? How much do subword encoding, context and head count change results? When do caching and compressed weights reduce the cost of local generation?

### Independent student technical report

Project owner   /   Aakansh. Codex implemented the software, ran local experiments and drafted the materials from the project specification. This descriptive study has no peer review or claim of algorithmic novelty.

![AakanshGPT: An Experimental Study of Small-Scale Autoregressive Transformers on Consumer Hardware](../figures/architecture.png)

## Introduction and related work

### A deliberately narrow language task

The task is to continue short English stories from a prefix. The model receives neither instructions nor human preferences. Measuring conditional likelihood is tractable even where rating narrative consistency is difficult.

### From self-attention to generative decoding

The Transformer [1] mixes sequence positions with attention. Causal language models such as GPT-3 [2] factor a joint sequence into successive predictions. This study uses only the decoder, with learned positions and pre-normalization. TinyStories [3] motivates a limited vocabulary domain for very small models.

### Experimental precedents

Subword segmentation [4] motivates iterative pair merging. Scaling studies [5] motivate holding budgets fixed. Here the models share only one corpus and a short schedule, so a power law would be unjustified. Integer inference work [6] motivates measuring memory and speed independently. The present implementation packs storage and reconstructs floating-point tensors.

### Hardware and scope

All neural runs used a Ryzen 7 7435HS laptop with an RTX 4050 Laptop GPU, about 24 GB of RAM, PyTorch 2.9.1+cu128 and 6,140 MiB reported device capacity. The machine also handled desktop workloads. Timings are local observations.

![Introduction and related work](../figures/parameters.png)

## Data and tokenization

### Dataset methodology

Use the first 100,000,000 bytes of TinyStories-train.txt [7], a synthetic English dataset. Discard the incomplete suffix, trim whitespace and deduplicate on case-folded whitespace-normalized text. This removed 1,067 entries. A seed-42 shuffle gives 98,996 training, 5,499 validation and 5,499 test documents. No official evaluation split was used. Shared templates and near-duplicates remain possible.

### Token inventory

The training split contains 87,623,891 characters and 17,242,473 whitespace words. Count adjacent UTF-8 byte pairs within regex pieces of the first 8,000 training stories. Replace the most frequent pair in affected pieces, retaining rule order. With 256 bytes, 3,839 merges and EOD, the inventory has 4,096 IDs. Training uses 3,896 distinct IDs across 22,305,244 token positions, stored in 44,610,488 bytes.

### Comparison on identical text

Character IDs reserve UTF-8 fallback and include EOD. On the first 200 held-out documents, Nano BPE used 45,131 IDs versus 177,241 for characters including joining newlines. Warm encoding rates were 13.43 and 9.38 MB/s. Trained on equal token counts, the models cost 1.320 and 2.741 bits/byte respectively. Divide summed NLL by ln(2) and content bytes, excluding EOD targets. Raw text exposure, vocabulary parameters and effective horizons differ.

![Data and tokenization](../figures/vocab.png)

## Mathematical foundations

### Embeddings and positions

For one-hot selector eᵢ and table E of shape V × D, eᵢᵀE selects row i because all other coefficients are zero. Add learned row Pₜ to form xₜ = E[i] + P[t]. The same table supplies output scores z = hEᵀ. The tied matrix is counted once.

### Scaled dot-product attention

Each head projects normalized X to Q, K and V using independent affine maps. For head width d, the variance of a dot product of d independent zero-mean unit-variance products is d. Dividing by √d gives unit variance under this approximation. Let sᵢⱼ = qᵢ·kⱼ/√d for j ≤ i and negative infinity otherwise.

### Stable softmax and causal masking

Divide exp(sᵢⱼ − m) by the sum over keys, where m is the row maximum. The common factor exp(−m) cancels and exponents never exceed zero. Forbidden keys get zero mass. The weighted sum of value rows has width d. Concatenate heads and project back to D.

### Layer normalization

For each position compute μ = Σ x / D and variance v = Σ (x − μ)² / D. Centering and multiplying by 1/√(v + 0.00001) gives approximately unit variance. Apply learned per-channel scale and bias. The calculation never pools future positions.

![Mathematical foundations](../figures/mask.png)

## Decoder architecture

### A shape trace

At batch 32 and context 256, the residual stream is [32,256,384]. Split packed projections into three tensors of shape [32,6,256,64]. Each head produces [32,256,256] attention scores. An output matrix recombines all six heads. A 384 → 1,536 → 384 MLP uses GELU(x) = x Φ(x), with Φ the standard normal CDF.

### Residual and parameter accounting

Each branch normalizes before the transformation and adds the branch back after 10% dropout. Attention and MLP matrices contribute 4D² and 8D² weights. Their biases add 9D, and the two norms add 4D. With L blocks and context C, the total is (V+C)D + L(12D²+13D) + 2D. Substituting L=6 and D=384 gives 12,318,720. The constructor checks the registered count.

### Sequence cost

Computing all query-key products requires H × T² × d multiply-adds. Value aggregation has the same order, giving O(T²D) per block plus O(TD²) for dense projections. Manual scores occupy O(HT²) entries per example. Optimized attention can avoid materializing all entries at once.

![Decoder architecture](../figures/projections.png)

## Training methodology

### Loss and gradient descent

For target y, negative log softmax is log Σ exp(zⱼ) − zᵧ. Differentiating gives pⱼ minus the indicator for j=y. Average over batch and time. Backpropagation applies the chain rule to compute g. A first-order approximation predicts a decrease of η times the squared gradient norm for a small step −ηg.

### AdamW

Clip the global norm at 1. Form m = 0.9 m_old + 0.1 g and v = 0.95 v_old + 0.05 g². Divide each by 1 minus its decay coefficient to the power of the update count, correcting zero initialization. Update weights by multiplying by (1 − 0.1η), then subtract η times corrected m divided by (√corrected v + 1e−8). All parameters share this decay.

### Training protocol

Use normal weight initialization with SD 0.02, zero linear biases, BF16 autocast and optimized scaled dot-product attention and normalization. Draw 8,192 targets per update in random packed windows with replacement. EOD marks boundaries without blocking attention. Warm up linearly for 200 updates to 0.0006, then decay by a half cosine to 0.00006. Base ran 12,500 updates, about 4.59 training-stream equivalents. Timing includes periodic validation and prior saves but excludes setup and the last file write.

![Training methodology](../figures/schedule.png)

## Results and evaluation metrics

### Checkpoint selection

Select the lowest validation cross-entropy on 32,768 fixed targets every 250 Base updates. The best step was 12,500. The final interval mean training loss was 1.7269 nats/token, versus 1.7288 validation. Test loss was 1.7536 on 131,072 targets. Across 512 consecutive windows the naive standard error was 0.0136. Adjacent windows can share stories, weakening independence.

### Perplexity

The geometric mean inverse probability equals exp(mean negative log probability). Test predictions use disjoint target windows with a single input overlap, resetting the context every 256 positions. Test evaluation restores FP32 weights. Only compare perplexities within the same tokenization.

### Count model controls

Add 0.01 to each possible next-ID count and divide by prefix count plus 0.01V. At a window start the trigram backs off to a bigram. On identical targets unigram, bigram and trigram perplexities were 413.72, 39.59 and 27.90. Base reached 5.78. Smoothing was fixed, so these are simple reference models. The learning curve gives no guarantee of convergence.

![Results and evaluation metrics](../figures/training.png)

## Scaling at equal token counts

### Experimental design

Train each size for 1,000 steps of 8,192 tokens, seed 42, with 100 warmup steps and the same decay, vocabulary and context. The short Base run has its own schedule. Width, depth and head count change together. GPU throughput is cumulative through the final validation. Allocation is the peak for live PyTorch tensors.

### Parameters   /   validation loss   /   thousand tokens per second

Nano         1,152,128     /     3.566     /     571.3<br>
Small        5,063,424     /     3.042     /     262.2<br>
Base         12,318,720     /     2.763     /     132.0<br>
Large        30,600,704     /     2.611     /     60.7

### A second budget

At approximately 113 trillion estimated FLOPs per run (6 × parameters × training tokens), validation loss was 3.087, 3.658, 4.103 and 5.098 in ascending size order. Nano received 2,000 updates and Large only 75. The reversed ranking cannot isolate capacity from schedule length, training exposure or the approximation used for compute.

### Interpretation

The smallest vocabulary-sharing model pays a substantial fixed embedding cost. Parameter count increases dense work and optimizer state. Equal token budgets leave different compute budgets. The dashboard gives a rough 6 × parameters × tokens proxy that omits detailed attention arithmetic. Single runs cannot distinguish architecture effects from seed variation or establish a universal scaling relationship.

![Scaling at equal token counts](../figures/scale.png)

## Context and head count

### Three paired seeds

Each Nano configuration saw 2,457,600 tokens per seed (42, 71 and 113). Hold the token batch constant while changing context, so the number of windows per update changes. Holding D=128 while changing heads keeps the number of projections fixed. Report final validation loss as mean ± sample SD. Timing includes short-run overhead.

### Context length   /   four heads

64t, 4h   4.254 ± 0.010   /   128t, 4h   4.298 ± 0.008   /   256t, 4h   4.332 ± 0.013

### Head count   /   256 positions

256t, 1h   4.329 ± 0.013   /   256t, 2h   4.331 ± 0.012   /   256t, 4h   4.332 ± 0.013   /   256t, 8h   4.334 ± 0.011

### Limits of inference

Changing positional table length changes model count. A context change also changes the fraction of targets near a window reset. All configurations use the same evaluation stream. Seeds share a reference condition, so the two sweeps are not independent replications. Tiny differences warrant more trials.

![Context and head count](../figures/context.png)

## Attention analysis

### A single recorded prefix

The little fox ran home because it was afraid of the rain.

### What the map measures

Rows are query positions and columns are key positions. Color represents normalized probability on a zero-to-one scale. The diagonal and lower triangle are legal. The first query has a single possible key, so probability one there follows from the mask alone.

### Layer comparison

For the final query, layer 1 head 1 gives its largest weight to position 5. Layer 6 head 4 peaks at position 0. Positions start at zero. Values, output projections, other heads and residual paths all affect the final prediction. To test causal influence one could perturb values and measure downstream logit differences against a matched control.

![Attention analysis](../figures/attention.png)

## Generation and memorization

### Decoding

Condition on “Once upon a time” and generate up to 96 new tokens with five seeds per method. Greedy is deterministic. Temperature divides logits before softmax. Top-K keeps ten candidates and top-P retains the shortest prefix reaching mass 0.90 at temperature one. Stop on EOD.

### Measured behavior

Mean unique-word fraction and repeated-trigram fraction, using case-folded whitespace words with punctuation retained. Repetition is one minus unique trigrams divided by total trigrams, zero if absent.<br>
Greedy  0.73 / 0.01     T 0.3  0.68 / 0.01     T 0.7  0.68 / 0.03     T 1.0  0.72 / 0.01     T 1.3  0.83 / 0.01     Top K  0.70 / 0.01     Top P  0.69 / 0.01

### Training overlap

Across 35 continuations, 0 matched a complete stripped training story exactly. Of 2370 distinct eight-word sequences summed per continuation, 662 appeared within a training document. The prompt was excluded. Common phrases can match by chance, greedy outputs repeat and this probe cannot rule out extraction. Diversity does not measure coherence.

![Generation and memorization](../figures/sampling.png)

## Inference optimization

### Cache derivation

Earlier keys and values remain unchanged while the prefix grows. Retain two tensors per layer, requiring 2LTD elements per sequence. Each subsequent query attends over T keys in O(TD) per layer instead of recomputing all O(T²D) pairwise terms. Rebuild after overflow because learned positions and available history change.

### Numerical check

Maximum absolute difference between manual full and cached optimized FP32 logits was 4.77e-06 on the attention example, within 0.0001 tolerance. Full optimized versus full manual difference was 5.72e-06. Unit tests check shorter inputs and rolling generation.

### Measured latency

Greedy batch-one decoding starts with 16 validation IDs and forces a fixed length. Warm up for 12 steps, synchronize CUDA and take the median of three trials. With 224 output tokens, optimized full recomputation gave 327.3 tokens/s and cached decoding gave 239.5 (0.73×). Cached first-token latency was 3.25 ms and subsequent latency averaged 4.18 ms/token in the median trial by decode time. Caching was slower at every tested optimized length. These timings exclude UI and tokenization.

![Inference optimization](../figures/inference.png)

## Compression and reconstruction

### A storage experiment inspired by BitShrink

Set qmax to 127 or 7. For each matrix row choose scale s = max(max absolute weight, 1e−12) / qmax. Round w/s to the nearest signed code and clamp. Multiplying the code by s reconstructs a value within half a step absent numerical error. Offset four-bit codes by eight and store two per byte. Keep one-dimensional vectors in FP32 for integer variants.

### Storage   /   decimal MB   /   test PPL   /   top-1 agreement

FP32     49.30     /     5.776     /     100.00%<br>
FP16     24.66     /     5.776     /     99.98%<br>
INT8     12.54     /     5.776     /     99.39%<br>
INT4     6.40     /     6.016     /     89.31%

### Interpretation

All files were reloaded and restored to FP32. Agreement compares the highest-scoring ID at each of 131,072 fixed test positions. Different predictions can compound during sampling. The runtime measurements include no native integer kernels and exclude file loading. They cannot establish a speedup from integer arithmetic.

![Compression and reconstruction](../figures/compression.png)

## Limitations and conclusion

### Domain comparison

The separate character-level Shakespeare run used 6,432 training passages split on blank lines and reached 2.127 nats per character-token on 47,104 test targets. Its dialogue format, vocabulary and split unit differ from TinyStories. It is an educational run and cannot support a direct comparison of raw perplexity.

### Failure modes

At step 250 the model repeated a phrase about playing with its mother. At step 12,500 the fixed 60-token continuation followed a cat encounter but ended mid-sentence. The displayed excerpts replace control characters with spaces for rendering. The raw outputs are stored in results/base.json. No human ratings were collected.

### Future work and conclusion

The primary run beat the count baselines on this specific held-out prefix. General conversational competence was never evaluated. A follow-up should match measured compute, use multiple corpora, bootstrap whole documents, evaluate blind samples and separate kernel effects from disk savings. Validation was repeatedly inspected and no formal significance tests were performed.

![Limitations and conclusion](../figures/evolution.png)

## References and reproducibility

### Sources

1. [Vaswani et al. (2017). Attention Is All You Need.](https://arxiv.org/abs/1706.03762)
2. [Brown et al. (2020). Language Models are Few-Shot Learners.](https://arxiv.org/abs/2005.14165)
3. [Eldan and Li (2023). TinyStories.](https://arxiv.org/abs/2305.07759)
4. [Sennrich, Haddow and Birch (2016). Neural Machine Translation of Rare Words with Subword Units.](https://arxiv.org/abs/1508.07909)
5. [Kaplan et al. (2020). Scaling Laws for Neural Language Models.](https://arxiv.org/abs/2001.08361)
6. [Dettmers et al. (2022). LLM.int8().](https://arxiv.org/abs/2208.07339)
7. [TinyStories dataset and source card.](https://huggingface.co/datasets/roneneldan/TinyStories)
8. [Karpathy. Tiny Shakespeare in char-rnn.](https://github.com/karpathy/char-rnn/tree/master/data/tinyshakespeare)
9. [Community Data License Agreement, Sharing 1.0.](https://cdla.dev/sharing-1-0/)

### Evidence

Use docs/reproduction.md for commands, data handling and environment details. The results directory contains raw training histories, generation settings in source, per-trial timings, validation sweeps and scoring outputs. The reference implementation exposes manual attention and normalization. Tests compare them with PyTorch operations.
