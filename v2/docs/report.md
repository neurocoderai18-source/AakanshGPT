# AakanshGPT: A Comparative Study of Transformer Architectures, Scaling and Efficient Language Model Inference on Consumer Hardware

Independent student technical report · V2.0 · No peer review

[Reproduction](reproduce.md) · [Model cards](../MODEL_CARD.md) · [Machine-readable records](../results) · [Figures](../figures)

## Abstract and research questions

Two small causal decoders trained from scratch on identical TinyStories windows. For the held-out sample, Modern reduced perplexity by 4.91% while using 48.3% more training time and 27.2% more peak allocated memory. Its smaller key-value state did not deliver a batch-one latency advantage on this laptop.

![Abstract and research questions](../figures/comparison.png)

### What can this comparison answer?

How do modern substitutions change quality, training cost and inference under near-equal parameter counts? Which early changes help at Nano scale? At which measured lengths does key-value reuse beat recomputation? Secondary tests cover domain shift, short-budget distillation, compression and retrieval.

The primary comparison has one seed per Base architecture. Eight smaller variants have three paired seeds each. The release covers 45 training executions and 570,425,344 processed targets. Repeated designs count toward cost only. This independent student technical project used Codex for implementation, execution, analysis and writing. No pretrained language weights or external generation APIs were used.

Evidence · [runs](../results/runs.json) · [quality](../results/quality.json) · [paired](../results/paired.json) · [totals](../results/totals.json)

## Related work and experimental scope

The decoder uses causal self-attention [1]. Modern draws on rotary positions [2], RMS normalization [3], gated linear units [4] and grouped KV projections [5,6]. LLaMA [8] motivates the combination of a pre-normalized decoder, rotary positions and gated activations. AakanshGPT is independent and unaffiliated with Meta. All runs begin from random weights, including grouped-query runs.

TinyStories [9] offers short synthetic narratives suited to small models. Online teacher matching follows the soft-target idea in [7]. The storage study uses simple symmetric rounding. GPTQ [10] provides context for more advanced post-training methods with error compensation.

### Audit of the earlier experiment

| V1 model | Parameters | Targets | Original PPL | Fresh PPL |
| --- | --- | --- | --- | --- |
| Nano | 1,152,128 | 8,192,000 | 36.324 | Unscored |
| Small | 5,063,424 | 8,192,000 | 21.571 | Unscored |
| Base | 12,318,720 | 102,400,000 | 5.776 | 5.365 |
| Large | 30,600,704 | 8,192,000 | 13.954 | Unscored |

The audit checked selected and latest weights against 29 histories, totaling 218,046,464 targets in 1,157.85 recorded seconds. Base used 749.75 s and 1,306.24 MiB. Reconstructed V1 INT4 achieved 7.705× storage compression and 6.016 perplexity. Values match historical rounding.

The original packed evaluation scored 131,072 targets. Under the new document protocol V1 Base scored 5.425 on 512 screened old stories and 5.365 on the fresh set. These changed denominators explain why the historical score cannot serve as the new Classic control. V1 also gave Base 12.5 times the exposure of each other main size.

Evidence · [audit](../results/audit.json) · [bridge](../results/bridge.json) · [replay](../results/replay.json)

## A new test set with the old tokenizer

The historical pipeline verifies the first 100,000,000 bytes of a pinned TinyStories training source, drops the incomplete final document, collapses case and whitespace duplicates and shuffles documents with seed 42. Five percent each go to development and test, rounded down. The training subset supplies 8,000 stories for byte BPE. Refitting reproduced all 3,839 ordered merges. With 256 byte IDs and an end marker this gives 4,096 IDs.

| Stream | Documents | Stored IDs | Distinct IDs |
| --- | --- | --- | --- |
| train | 98,996 | 22,305,244 | 3,896 |
| valid | 5,499 | 1,230,038 | 3,709 |
| test | 5,499 | 1,243,483 | 3,716 |
| dev | 512 | 115,678 | Same BPE |
| legacy_screened | 512 | 112,674 | Same BPE |
| final | 1,024 | 245,501 | Same BPE |

The final draw uses complete stories beyond byte 100,000,000 in a verified 153,600,000-byte prefix. After shuffling with seed 2026, screening 2,048 candidates removed 17 exact normalized duplicates. The first 1,024 survivors were reserved. No aligned 256-ID windows repeated in the historical scored slices.

### Screening and boundaries

For each candidate, index the eight smallest CRC32 hashes of five-word shingles. Compare hashed sets for shared anchors and reject Jaccard similarity of at least 0.8. No additional near copies against the reference were flagged. This scalable screen can miss paraphrases, partial copies and pairs without a shared anchor. The training corpus itself can contain similar templates.

Training uses packed stories separated by EOD. The final score resets at story boundaries and excludes EOD targets. Little-endian uint16 streams are memory mapped, verified by digest and staged on device. The 244,477 content IDs cover 955,365 UTF-8 bytes. No raw stories are distributed.

Evidence · [corpus](../results/corpus.json) · [audit](../results/audit.json)

## Classic decoder and attention

![Classic decoder and attention](../figures/classic.png)

Write X as a batch of T vectors of width D. Classic adds learned position vectors to token embeddings. Each pre-normalized residual sublayer computes x + dropout(f(norm(x))). The two functions are causal attention and a positionwise GELU network. The readout applies the token table transposed after a final norm.

### From dot products to probabilities

For one head let Q, K and V be projections of shape [B,T,k]. With independent unit-variance, zero-mean coordinates, a dot product sums k products of variance one. Dividing by √k controls score variance. Add zero at legal positions and negative infinity at future keys. A = softmax(QKᵀ / √k + mask) normalizes each row over legal keys. AV is the weighted mixture of values.

Concatenate six heads and apply a learned output projection. The readable implementation materializes scores. Training uses PyTorch scaled dot-product attention. Tests compare outputs, check that rows sum to one and verify earlier logits cannot change when future input changes.

Evidence · [base_classic](../results/base_classic.json) · [anatomy](../results/anatomy.json)

## Modern decoder and rotary positions

![Modern decoder and rotary positions](../figures/modern.png)

Position m rotates query and key coordinate pair j through mωⱼ, where ωⱼ = θ^(−2j/k), θ = 10,000. In each plane (a,b) becomes (a cos φ − b sin φ, a sin φ + b cos φ). Squaring and summing cancels the cross terms, so the length is preserved. For query m and key n, R(mω)ᵀR(nω) = R((n−m)ω). The projected dot product thus depends on relative phase [2].

A cached prefix of length p makes the next chunk use rows p through p+T−1. Previous keys are already rotated. Values are untouched. Frequencies and tables start in FP32 and slices use the projection dtype. Numerical tests cover zero position, sign, norm, shift invariance and split calls.

Modern removes projection biases and uses three KV heads. A synthetic Base probe reached 60.7k targets/s with native grouped-query dispatch and 94.0k with explicit head expansion. Training used the latter. These probes measure short warmed updates, separate from recorded training throughput.

Evidence · [base_modern](../results/base_modern.json) · [probe](../results/probe.json) · [probe_native](../results/probe_native.json)

## Normalization and feedforward gates

LayerNorm subtracts the channel mean μ and scales by 1 / √(mean((x−μ)²)+ε), then applies gain and offset. RMSNorm [3] omits centering and offset. Let r² = Σ xᵢ² / D. Dividing by √(r²+ε) gives mean square r²/(r²+ε) before learned gain. The channel output is γᵢxᵢ / √(r²+ε), using ε = 0.00001. A uniform shift generally changes it.

![Normalization and feedforward gates](../figures/gates.png)

Classic computes GELU(a)=aΦ(a), where Φ is the standard normal CDF. A gated branch [4] uses g = xW₁, v = xW₃ and h = (g sigmoid(g) ⊙ v)W₂. The derivative into v is scaled by SiLU(g). A single fused projection splits into independent gate and value channels.

Two conventional matrices use roughly 2DF weights. Three gated matrices use 3DF. Equating 3DF with the original 8D² gives F near 8D/3. The actual search also compensates for shared KV, lost position rows and offsets, using the closest multiple of eight across the full model.

Evidence · [probe](../results/probe.json) · [ablation](../results/ablation.json)

## Grouping, cache size and counts

For H query heads, G KV heads and k=D/H, query h reads group floor(hG/H). G=H gives multi-head attention. G=1 gives multi-query attention [6]. Intermediate divisors implement GQA [5]. Six queries and three groups map to 0,0,1,1,2,2. Only grouped tensors persist, although expansion still costs temporary work.

Two arrays per layer give 2LBGtk × bytes per scalar for t stored positions. With L=6, B=1, t=256, k=64 in FP32, Classic needs 4.50 MiB and Modern 2.25 MiB. Preallocation uses capacity instead of live length. Logical cache memory excludes allocator and activation overhead.

### Count every learned scalar once

Let b be the projection bias flag, u=2 for gated FF or 1 otherwise, N=D for RMSNorm or 2D for LayerNorm and P=C for learned positions or 0 for rotary. Per block sum QKV, output, expansion, contraction and two norms. This gives (D+b)(D+2Gk+D+uF) + (F+b)D + 2N. Add L copies to D(V+P)+N. Tying removes a second VD term.

| Size | L / D / H | G modern | F classic / modern | Classic | Modern |
| --- | --- | --- | --- | --- | --- |
| Nano | 3 / 128 / 4 | 2 | 512 / 416 | 1,152,128 | 1,151,872 |
| Small | 5 / 256 / 4 | 2 | 1024 / 792 | 5,063,424 | 5,075,712 |
| Base | 6 / 384 / 6 | 3 | 1536 / 1168 | 12,318,720 | 12,305,280 |
| Large | 9 / 512 / 8 | 4 | 2048 / 1552 | 30,600,704 | 30,639,616 |
| Xl | 12 / 576 / 9 | 3 | 2304 / 1808 | 50,520,960 | 50,481,216 |

Default context is 256, except XL at 512. All pairs differ by under 0.25%. The probe grid describes supported shapes. Only the configurations listed in the training records received data.

Evidence · [probe](../results/probe.json) · config.json

## Training controls and recovery

The laptop used Windows, Ryzen 7 7435HS, about 24 GB system RAM, RTX 4050 Laptop GPU with 6 GiB dedicated VRAM, Python 3.12.10 and PyTorch 2.9.1+cu128. CUDA BF16 autocast with FP32 parameters, fused AdamW and causal SDPA fit the measured sizes. No hardware tuning or cloud training was used.

| Family | Fits | Steps done per fit | Context | Validation cadence |
| --- | --- | --- | --- | --- |
| Small pilot pair | 2 | 128 | 256 | 64 |
| Base pair | 2 | 12,288 | 256 | 512 |
| Nano variants | 24 | 256 | 256 | 128 |
| Classic scale | 3 | 1,280 | 256 | 512 |
| Student pair | 2 | 640 | 256 | 128 |
| Context | 4 | 256 | 128 to 1,024 | 128 |
| Modern XL | 1 | 256 | 512 | 512 + early checks |
| Classic Large | 1 | 30,720 | 256 | 512 |
| Fixed widths | 6 | 256 | 128 to 1,024 | 128 |

The paired Small pilots ended at development losses 4.601 and 4.797. The principal runs used 32 windows of 256 labels per update. A separate CPU generator seeded 951 selected the same starts with replacement for both. Each run records the complete planned order digest. The model seed was 42. Matched seeds do not force identical random initializations or dropout masks.

Weights start with SD 0.02, linear offsets at zero, dropout 0.1. AdamW uses β = (0.9, 0.95), weight decay 0.1 and global gradient norm cap 1. Linear warmup lasts min(200, floor(steps/10)) updates, followed by 0.0006 × (0.55 + 0.45 cos(π × progress)). Extra common milestones supplement periodic checks.

Use the first 32,768 packed development labels. Save the lowest-loss state and a separate recovery file with optimizer, CPU and GPU RNG. XL and KD accumulate two 4,096-target passes. Recoverable backward memory failures halve the microbatch. Clocks include intervals between checks and omit final persistence. Large resumed after step 6,656. Idle time is excluded.

Evidence · [pilot_classic](../results/pilot_classic.json) · [pilot_modern](../results/pilot_modern.json) · [base_classic](../results/base_classic.json) · [base_modern](../results/base_modern.json) · [totals](../results/totals.json)

## Predictive gains and their cost

Given logits z and true ID y, the conditional probability is exp(zᵧ)/Σ exp(zᵢ). Taking minus its natural log gives logsumexp(z)−zᵧ. Sum across valid targets and divide by count for cross-entropy. Exponentiating inverts the geometric mean probability to give perplexity. Divide total nats by ln(2) and the UTF-8 byte count for bits per byte.

Each story starts with an EOD input. Disjoint groups of up to 256 targets use the immediately preceding ID as the first input. Ignore target padding. The final one-seed comparison uses both step 12,288 checkpoints, also their development minima.

| Measure | Classic | Modern |
| --- | --- | --- |
| Train CE, last interval | 1.7315 | 1.6656 |
| Packed dev CE | 1.7300 | 1.6897 |
| Test CE | 1.68269 | 1.63234 |
| Test PPL | 5.37999 | 5.11581 |
| Top 1 / top 5 | 58.23% / 84.23% | 59.22% / 84.97% |
| Bits per byte | 0.62122 | 0.60263 |
| Targets / second | 133,243 | 89,866 |
| Seconds | 755.48 | 1,120.15 |
| Peak allocated MiB | 1,490.95 | 1,895.87 |

### Statistical analysis

For each story retain the two NLL sums and its length. Draw 1,024 shared story indices with replacement 5,000 times using seed 772. Divide each resampled loss-sum difference by the resampled token count. The length-weighted effect on the original set was −0.05035 nats/ID, with a percentile 95% interval [−0.05374, −0.04701]. Modern had lower loss on 81.64% of stories.

The PPL ratio is exp(−0.05035) = 0.95090. This interval describes test sampling conditional on a fixed pair. Story templates may reduce independence. Seed variation remains unmeasured at Base.

Evidence · [quality](../results/quality.json) · [document_losses](../results/document_losses.json) · [paired](../results/paired.json) · [runs](../results/runs.json)

## Identical checkpoints across sizes

![Identical checkpoints across sizes](../figures/learning.png)

| Model | 1.05M | 5.24M | 10.49M | 26.21M | 52.43M | 100.66M |
| --- | --- | --- | --- | --- | --- | --- |
| Nano | 5.731 | 3.652 | 3.155 | — | — | — |
| Small | 4.765 | 3.172 | 2.693 | — | — | — |
| Base | 4.429 | 2.947 | 2.485 | 2.082 | 1.871 | 1.730 |
| Large | 4.279 | 2.831 | 2.387 | — | — | — |
| Modern Base | 4.498 | 2.656 | 2.299 | 1.992 | 1.811 | 1.690 |

Entries are measured packed development nats/ID under a shared 12,288-step schedule. The first four rows are Classic. Dashes indicate where short fits stopped. At 10.49M targets the 12.3M Modern Base had a lower loss than 30.6M Classic Large. That comparison combines architecture and capacity.

Modern trailed at the first point and led at the second. At the first recorded loss below 2.0, Modern had processed 25.17M targets in 270 s versus 37.75M in 286 s for Classic. The interval between checks limits time-to-threshold precision. Lower loss at equal tokens does not ensure lower loss at equal time.

Evidence · [scaling](../results/scaling.json) · [runs](../results/runs.json)

## Compute, exposure and feasibility

![Compute, exposure and feasibility](../figures/compute.png)

Dense matrix multiplication gives about two operations per parameter and position. Adding two backward products gives the rough proxy 6PN. It excludes attention terms, optimizer work and memory traffic. The Base pair used 7.44 and 7.43 PFLOP by this convention, or 8.17 and 8.18 targets per parameter. The 22.31M-position stream was sampled repeatedly.

The separate Classic Large schedule completed 251,658,240 targets in 72.28 training minutes. Its selected step 30,208 (247,463,936 targets) gave test PPL 4.458. Its longer cosine horizon and additional exposure prevent an architecture-only comparison.

Modern XL completed 2,097,152 targets at 28,461/s, peak 3,270 MiB and PPL 29.696. This was a trained feasibility trial, 256 of 30,720 planned steps. Completing the schedule would take about 146 more minutes at the observed rate. The study prioritised Base and Large. No 250M or 500M XL result is claimed. Recorded training clocks sum to 113.10 minutes, excluding evaluation studies and downtime.

Evidence · [runs](../results/runs.json) · [scaling](../results/scaling.json) · [long_large](../results/long_large.json) · [xl](../results/xl.json) · [totals](../results/totals.json)

## What helped early learning?

![What helped early learning?](../figures/ablation.png)

| Variant | Params | Train | Dev | Δ dev ± SD | PPL ± SD |
| --- | --- | --- | --- | --- | --- |
| classic | 1,152,128 | 4.580 | 4.447 | +0.000 ± 0.000 | 85.43 ± 1.04 |
| rope | 1,150,200 | 4.444 | 4.292 | -0.155 ± 0.023 | 73.08 ± 0.98 |
| rms | 1,151,232 | 4.598 | 4.462 | +0.016 ± 0.004 | 86.85 ± 1.35 |
| swiglu | 1,155,728 | 4.618 | 4.471 | +0.025 ± 0.017 | 87.57 ± 0.60 |
| gqa | 1,151,936 | 4.571 | 4.441 | -0.005 ± 0.002 | 85.11 ± 0.94 |
| rope_rms | 1,149,304 | 4.464 | 4.309 | -0.138 ± 0.023 | 74.36 ± 1.01 |
| trio | 1,149,856 | 4.474 | 4.300 | -0.146 ± 0.016 | 73.59 ± 1.10 |
| modern | 1,151,872 | 4.497 | 4.324 | -0.122 ± 0.035 | 75.38 ± 1.77 |

Each row averages 2,097,152-target fits with seeds 42, 71 and 113. The paired development difference subtracts Classic within seed. The last column is the arithmetic mean of three held-out perplexities. The trio combines rotary, RMS and gated FF with MHA and biases. Modern also groups KV and removes biases.

RoPE alone had the lowest mean early loss. RMSNorm and SwiGLU alone increased it. Width adjustment, three seeds and multiple comparisons make these exploratory contrasts. The short schedule cannot support a claim about convergence.

Evidence · [ablation](../results/ablation.json) · [runs](../results/runs.json) · [short_decode](../results/short_decode.json)

## Training and generation costs

| Variant | Train IDs/s | Peak MiB | Seconds | Decode IDs/s ± SD |
| --- | --- | --- | --- | --- |
| classic | 485,813 | 1009 | 4.32 | 566.2 ± 27.6 |
| rope | 445,760 | 1034 | 4.71 | 368.9 ± 11.9 |
| rms | 457,175 | 1046 | 4.59 | 405.8 ± 28.5 |
| swiglu | 463,161 | 1036 | 4.53 | 544.2 ± 3.1 |
| gqa | 474,182 | 1031 | 4.42 | 506.5 ± 2.7 |
| rope_rms | 407,522 | 1067 | 5.15 | 295.7 ± 13.1 |
| trio | 392,952 | 1086 | 5.34 | 294.7 ± 3.2 |
| modern | 392,797 | 978 | 5.34 | 289.4 ± 3.3 |

Timing uses the same laptop. Short decode uses static storage, one sequence, a terminal length of 64 and 16 forced steps with three measured trials. The table gives means over the three model seeds. Differences include hardware drift. Peak allocation measures live PyTorch tensors, including the training streams and any tensors still resident in the process.

### A second grouping control

With hidden width fixed at 512, GQA changed development loss by -0.0007 ± 0.0137 nats/ID across paired seeds. This check changes parameter count to 1,102,592. In the primary comparison the compensated GQA effect was −0.0052 ± 0.0018. The fixed-width changes differ in sign across seeds, weakening a claim of a grouping benefit alone.

The 256-position context run duplicated the Modern seed-42 configuration. Count both physical runs for training cost, but use only the original seed in the paired ablation. Fixed-width context reuses the 256 result. Convergence time is unresolved because a short half-way check and endpoint do not establish a plateau.

The secondary controls were specified after the primary measurements. Model selection continued to use development loss. The full design and exploratory additions are distinguished in protocol.md and extensions.md.

Evidence · [ablation](../results/ablation.json) · [short_decode](../results/short_decode.json) · [totals](../results/totals.json)

## Why the original cache lost

The historical 224-ID greedy benchmark measured 327.3 IDs/s without cache and 239.5 with cache. A five-trial replay on the same V1 weights yielded 333.9 and 252.5. The direction survived. A second protocol uses identical dev inputs and 16 supplied continuation IDs to isolate the model path. This removes divergence from sampling and avoids reading a choice back to Python every step.

The grid tests V1 and both Base models at terminal lengths 32, 64, 128 and 256. Separate Nano models and XL extend coverage through 512 and Nano through 1,024. Batch sizes are one and four. Each trial prefills length minus 16. First-token time includes device argmax. Decode throughput divides batch × 16 by the median decode duration over five trials after two warmups. CUDA events bracket device work, with a final synchronization. P95 pools 80 step times.

| Base / path | Prefill | First | Median | P95 | IDs/s | KV MiB | Peak MiB |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Classic full | 3.32 | 3.39 | 3.30 | 3.86 | 296 | 0.00 | 73.0 |
| Classic legacy | 3.42 | 3.48 | 4.63 | 5.08 | 214 | 4.50 | 71.8 |
| Classic dynamic | 3.34 | 3.40 | 3.72 | 4.10 | 266 | 4.50 | 71.8 |
| Classic static | 3.81 | 3.87 | 3.81 | 4.07 | 259 | 4.50 | 69.6 |
| Modern full | 7.26 | 7.32 | 7.15 | 7.50 | 140 | 0.00 | 72.4 |
| Modern legacy | 7.06 | 7.12 | 8.24 | 8.98 | 120 | 2.25 | 71.9 |
| Modern dynamic | 7.01 | 7.06 | 7.32 | 8.04 | 135 | 2.25 | 71.9 |
| Modern static | 7.38 | 7.42 | 7.32 | 7.97 | 135 | 2.25 | 68.8 |

Latencies are milliseconds at batch one, terminal length 256. FP32 comparisons against a complete pass used atol 0.0005 and rtol 0.0001. All recorded argmax choices matched. Maximum absolute deviation was 0.0000172. Peak includes live weights, reference logits and temporary storage. Logical KV counts allocated capacity for static and current length for dynamic.

Across eight Classic steps, legacy made 96 joins and 48 triangular masks. Dynamic kept 96 joins and dropped those masks. Static replaced joins with 96 slice copies. A lone appended query may read all previous keys. For a chunk of t rows against n keys the last legal column is row + n − t.

Evidence · [audit](../results/audit.json) · [replay](../results/replay.json) · [cache](../results/cache.json) · [profile](../results/profile.json)

## Where did reuse win?

![Where did reuse win?](../figures/cache.png)

At batch one no Base cache beat full recomputation on the measured grid. At batch four Classic dynamic first won at 256, reaching 1,129 versus 850 IDs/s. Static also won there. Neither optimized Modern path beat full on the same grid. At four sequences the 1,024-capable Nano first won with dynamic caching at 1,024 and XL already won at 256 on its two-point grid.

Smaller model traces show marginal wins followed by losses. A first win denotes an observed point, with no monotonicity guarantee. Ordered trials, background load and the small repetition count limit precision. Batch-one timing near a tie should be repeated.

Full recomputation repeats old projections and attention. Cached paths reuse them but launch many small operations. Removing redundant masks helped relative to the legacy control. Static slicing also has dispatch costs. Host submission and event intervals were similar for these Base trials. This is compatible with dispatch pressure, but host timing includes driver work and possible blocking.

Evidence · [cache](../results/cache.json) · [crossover](../results/crossover.json) · [profile](../results/profile.json)

## A fixed-trace launch diagnostic

![A fixed-trace launch diagnostic](../figures/launch.png)

This secondary test captures a fixed 16-step GPU operation sequence, excluding prefill and any host decisions. Both paths include device argmax and concatenate the answers. The dynamic path begins from the same immutable prefill state. Compare ten paired timings in alternating order after warmup.

| Base | IDs | Mode | Eager/s | Replay/s | Ratio | Capture ms |
| --- | --- | --- | --- | --- | --- | --- |
| Classic | 64 | full | 329.0 | 1377.4 | 4.19 | 41.0 |
| Classic | 64 | dynamic | 296.6 | 2113.7 | 7.13 | 37.6 |
| Classic | 256 | full | 341.6 | 666.4 | 1.95 | 41.7 |
| Classic | 256 | dynamic | 311.2 | 1528.6 | 4.91 | 36.7 |
| Modern | 64 | full | 156.6 | 1212.0 | 7.74 | 73.2 |
| Modern | 64 | dynamic | 152.4 | 1484.1 | 9.74 | 80.5 |
| Modern | 256 | full | 157.1 | 540.9 | 3.44 | 69.6 |
| Modern | 256 | dynamic | 154.5 | 1238.9 | 8.02 | 70.9 |

CUDA Graph replay and eager choices were required to agree. The minimum agreement with a complete pass was 100.0%. The replay-to-eager throughput ratio ranged from 1.95 to 9.74. The table uses one sequence and fixed buffer addresses.

Replay can reduce both dispatch and allocation overhead. The test cannot identify a pure Python cost in isolation. It omits recapture for changes of shape, real-time token decisions and sampling. The interactive dashboard uses eager CPU generation. Extrapolating graph-trace rates to interactive serving would be misleading.

Evidence · [launch](../results/launch.json) · [cache](../results/cache.json)

## Longer inputs and retrieval

![Longer inputs and retrieval](../figures/context.png)

| IDs | Dev | Test PPL | Suffix CE | MiB train | KV KiB | 64-ID recall | Long recall |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 128 | 4.362 | 78.49 | 4.366 | 1254 | 192 | 23.8% | 24.2% |
| 256 | 4.305 | 73.80 | 4.306 | 1259 | 384 | 25.0% | 25.0% |
| 512 | 4.349 | 77.25 | 4.362 | 1265 | 768 | 25.0% | 25.0% |
| 1024 | 4.360 | 78.58 | 4.376 | 1276 | 1536 | 25.0% | 25.0% |

Each Modern Nano saw 2.10M targets. The suffix comparison predicts the same final 64 labels in 128 packed windows. Dense attention has LHT² score slots per sequence. KV storage grows linearly. Fixed batch targets reduce the number of sequences as context grows. The original width also changes with the Classic matching budget.

The four-way zero-shot probe shuffles animal-colour facts, inserts development filler and asks for one colour. The 256 trials balance correct labels and query keys. No synthetic trials entered training. Individual words or facts may occur naturally. Results around the 25% baseline, including the short control, provide no reliable evidence of learned retrieval.

Evidence · [long_context](../results/long_context.json) · [fixed_context](../results/fixed_context.json) · [cache](../results/cache.json)

## Controlling the feedforward width

Increasing the reference Classic context adds embedding parameters. The automatic matching rule gave the original Modern Nano more feedforward capacity at longer lengths. A secondary fit holds hidden width at 416 with 1,151,872 parameters throughout. It reuses the original 256 model.

| IDs | Original params | Fixed dev | Fixed test PPL | Suffix CE | Long recall |
| --- | --- | --- | --- | --- | --- |
| 128 | 1,133,440 | 4.2813 | 72.18 | 4.2815 | 25.00% |
| 256 | 1,151,872 | 4.3051 | 73.80 | 4.3056 | 25.00% |
| 512 | 1,188,736 | 4.3332 | 75.91 | 4.3427 | 25.00% |
| 1024 | 1,253,248 | 4.3390 | 76.93 | 4.3478 | 25.00% |

At fixed width the suffix loss rose from 4.281 to 4.348 as length increased, while all four recall scores were 25%. Even at equal width the count and positions of sampled windows change with context. A 1,024-ID window frequently contains multiple stories. Increasing the number of unrelated preceding tokens need not improve predictive quality on the common suffix.

| Fixed Nano | Prefix | Batch | Full ms | Dynamic ms | Static ms |
| --- | --- | --- | --- | --- | --- |
| fixed_ctx_128 | 128 | 1 | 3.436 | 3.422 | 3.440 |
| fixed_ctx_128 | 128 | 4 | 3.341 | 3.373 | 3.678 |
| ctx_256 | 256 | 1 | 3.495 | 3.421 | 3.389 |
| ctx_256 | 256 | 4 | 3.291 | 3.362 | 3.405 |
| fixed_ctx_512 | 512 | 1 | 3.367 | 3.408 | 3.411 |
| fixed_ctx_512 | 512 | 4 | 3.328 | 3.382 | 3.491 |
| fixed_ctx_1024 | 1024 | 1 | 3.525 | 3.508 | 3.492 |
| fixed_ctx_1024 | 1024 | 4 | 4.222 | 3.391 | 3.386 |

The timing rows are median decode milliseconds for the fixed-width models. Each trace ends at capacity. Exact shapes, timings, suffix starts and synthetic label construction are available in the implementation and records.

Evidence · [fixed_context](../results/fixed_context.json) · [quality](../results/quality.json) · [long_context](../results/long_context.json) · [context_timings](../results/context_timings.json)

## A larger teacher and a small effect

Let p be the frozen teacher softmax at temperature τ and q the corresponding student distribution. KL(p||q) = Σ pᵢ log(pᵢ/qᵢ), the student cross-entropy under p minus teacher entropy. The objective averages 0.5 times ordinary CE and 0.5 times τ²KL at τ=2. Softening reduces both logit derivatives and probability gaps at high temperatures, motivating τ² [7]. Flatten positions before the batch mean.

![A larger teacher and a small effect](../figures/distillation.png)

| Model | PPL | Agree | Seconds | File MB | Decode/s |
| --- | --- | --- | --- | --- | --- |
| hard | 29.612 | 42.86% | 22.59 | 20.27 | 345.1 |
| kd | 29.542 | 42.55% | 54.40 | 20.27 | 271.8 |
| base_modern | 5.116 | 100.00% | 1120.15 | 49.24 | 151.0 |

Each Classic Small student used the same 5,242,880 targets. Relative to the trained teacher, the smaller architecture removes 58.85% of parameters and about 59% of file bytes. Both students share that saving. KD used 16 examples per microbatch versus 32 and included online teacher inference. Its time cost was 2.41×. The paired gap was −0.00239 nats [−0.00526, +0.00047]. Teacher agreement fell slightly. No clear advantage emerged.

Evidence · [hard](../results/hard.json) · [kd](../results/kd.json) · [paired](../results/paired.json) · [runs](../results/runs.json) · [short_decode](../results/short_decode.json)

## Quantisation and reconstruction

For b-bit signed symmetric quantisation choose Q = 2^(b−1)−1 and s = max(max|w|, 10⁻¹²)/Q per matrix, row or 64-value group. Round w/s and clip to ±Q. Reconstruct by multiplying by s. The nearest grid has half-step error bound before clipping. For INT4 add eight and pack two codes per byte. Keep padding, scales, shapes and container overhead in the actual file size.

| File | Runtime | MB | Ratio | PPL | Agree | Peak MiB | ms | IDs/s |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| fp32 | fp32 | 49.23 | 1.00 | 5.1158 | 100.00% | 62.1 | 6.70 | 148.6 |
| fp16 | fp32 | 24.62 | 2.00 | 5.1158 | 99.98% | 62.1 | 7.03 | 141.8 |
| fp16 | fp16 | 24.62 | 2.00 | 5.1158 | 99.89% | 34.3 | 7.20 | 138.2 |
| bf16 | fp32 | 24.62 | 2.00 | 5.1158 | 99.85% | 62.1 | 7.06 | 139.9 |
| bf16 | bf16 | 24.62 | 2.00 | 5.1162 | 99.27% | 34.3 | 7.16 | 139.2 |
| 8_tensor | fp32 | 12.34 | 3.99 | 5.1196 | 98.56% | 62.1 | 6.70 | 146.7 |
| 8_row | fp32 | 12.45 | 3.95 | 5.1163 | 99.46% | 62.1 | 6.82 | 147.1 |
| 8_group | fp32 | 13.11 | 3.76 | 5.1164 | 99.55% | 62.1 | 6.86 | 147.1 |
| 4_tensor | fp32 | 6.19 | 7.95 | 7.4273 | 69.83% | 62.1 | 6.71 | 148.9 |
| 4_row | fp32 | 6.30 | 7.82 | 5.2909 | 90.40% | 62.1 | 7.01 | 142.0 |
| 4_group | fp32 | 6.96 | 7.07 | 5.2334 | 92.39% | 62.1 | 6.68 | 149.1 |
| mixed | fp32 | 6.96 | 7.07 | 5.2334 | 92.39% | 62.1 | 6.81 | 146.3 |
| rank | fp32 | 7.75 | 6.36 | 5.1802 | 94.24% | 62.1 | 6.68 | 148.7 |

Scores use Modern Base and agreement with FP32 top-1 predictions. Timing uses static caching at batch one and terminal length 128. Rows labeled fp16 or bf16 runtime use reduced floating-point projections with FP32 RMS reductions and FP32 phase tables before slicing. All integer schemes reconstruct matrices to FP32. Timings omit deserialization and unpacking. There is no native INT4 speed claim.

Group INT4 compressed the file by 7.07× with a PPL increase of 0.118. Whole-tensor INT4 saved more storage but lost substantially more quality. The two floating-point runtimes illustrate why storage dtype and execution dtype belong in separate columns.

Evidence · [compression](../results/compression.json) · [sensitivity](../results/sensitivity.json)

## Which weights need more precision?

![Which weights need more precision?](../figures/compression.png)

The curve compares measured size and test PPL at reconstructed FP32. Another point dominates if both metrics are no greater and one is smaller. Tiny serialization metadata differences can break numerical ties. Per-family effects were estimated on 128 development stories before scoring the policies.

| Group INT4 intervention | Dev CE | Change in nats |
| --- | --- | --- |
| shared | 1.642915 | +0.009658 |
| attention | 1.638571 | +0.005314 |
| feedforward | 1.641248 | +0.007991 |
| input_only | 1.635289 | +0.002031 |
| readout_only | 1.640959 | +0.007702 |

The rank file compressed 6.36× at PPL 5.180. The tied table was most sensitive. Temporary lookup overrides separate input and output effects. The initial threshold promoted no matrices because all penalties were below 0.01. The mixed row thus duplicates group INT4 with FP32 gains. The exploratory rank rule protects only the highest-cost family with group INT8. It was specified from development sensitivity after the first study. Both policies are retained.

Evidence · [compression](../results/compression.json) · [sensitivity](../results/sensitivity.json)

## What the checkpoints actually wrote

The fixed suite contains 56 prompts in seven groups spanning beginnings, characters, dialogue, narratives, unusual events, repetition and outside-domain text. The sampler uses temperature 0.8, the top 40 logits and up to 64 new IDs. A seeded uniform table aligns inverse-CDF draws across checkpoints. EOD ends each recorded continuation. The following examples use the first prompt without editorial corrections.

![What the checkpoints actually wrote](../figures/probabilities.png)

### Classic Base · prompt plus continuation

“Once upon a time there was a girl named Anna. She was very stubborn and liked to do things her own way. One day Anna was playing with her favourite toy and she got very tired. She sat down and closed her eyes. Suddenly, Anna heard a voice. It was her mom! She said, “Anna, it'”

### Modern Base · prompt plus continuation

“Once upon a time there was a little girl called Jane. She was very excited one day because she was going on a holiday with her family. When they got to the beach, Jane noticed a big, green wave coming into the water. She quickly ran over to it and started to splash around in the water. Jane laughed and splashed for”

The excerpts preserve abrupt endings. Line breaks are displayed as spaces. Raw JSON includes exact strings, first-step scores, IDs and prompt indices. There was no human rating panel.

Evidence · [samples_base_classic](../results/samples_base_classic.json) · [samples_base_modern](../results/samples_base_modern.json) · [generation](../results/generation.json)

## Diversity across checkpoints

![Diversity across checkpoints](../figures/evolution.png)

| Model | D1 | D2 | D3 | Repeat | H bits | IDs | Vocab |
| --- | --- | --- | --- | --- | --- | --- | --- |
| scale_nano | 0.757 | 0.952 | 0.989 | 0.011 | 7.30 | 54.5 | 12.0% |
| scale_small | 0.707 | 0.923 | 0.967 | 0.015 | 7.43 | 57.2 | 14.0% |
| base_classic_1280 | 0.704 | 0.929 | 0.982 | 0.018 | 7.43 | 59.8 | 14.1% |
| scale_large | 0.706 | 0.908 | 0.960 | 0.022 | 7.42 | 55.8 | 13.8% |
| long_large | 0.734 | 0.944 | 0.985 | 0.015 | 7.81 | 59.6 | 17.3% |
| xl | 0.777 | 0.932 | 0.955 | 0.009 | 7.09 | 49.0 | 10.3% |
| base_classic | 0.719 | 0.923 | 0.965 | 0.017 | 7.68 | 54.5 | 15.4% |
| base_modern | 0.704 | 0.909 | 0.957 | 0.025 | 7.74 | 57.3 | 16.2% |
| base_modern_1280 | 0.727 | 0.933 | 0.979 | 0.021 | 7.57 | 56.8 | 15.4% |
| hard | 0.737 | 0.944 | 0.986 | 0.014 | 7.09 | 55.2 | 10.1% |
| kd | 0.749 | 0.949 | 0.987 | 0.013 | 7.06 | 53.5 | 9.9% |

D1 through D3 average the fraction of distinct case-folded whitespace n-grams per output. Repetition is one minus D3 for eligible outputs and zero for shorter ones. H uses pooled ID frequencies. IDs is mean completion length. Vocab excludes EOD. The time series above uses the separate 48-ID training sampler. Diversity alone cannot distinguish fluent writing from noise.

Evidence · [generation](../results/generation.json) · [base_modern](../results/base_modern.json)

## Overlap with training stories

![Overlap with training stories](../figures/overlap.png)

| Model | Exact | With prompt | Longest | 8-gram hits | Max Jaccard | Duplicates |
| --- | --- | --- | --- | --- | --- | --- |
| scale_nano | 0 | 0 | 13 | 34 / 1990 | 0.097 | 0 |
| scale_small | 0 | 0 | 11 | 57 / 2155 | 0.097 | 0 |
| base_classic_1280 | 0 | 0 | 15 | 80 / 2229 | 0.138 | 0 |
| scale_large | 1 | 0 | 12 | 73 / 2119 | 0.075 | 0 |
| long_large | 0 | 0 | 21 | 203 / 2231 | 0.140 | 0 |
| xl | 1 | 0 | 9 | 15 / 1771 | 0.072 | 0 |
| base_classic | 2 | 0 | 15 | 144 / 1998 | 0.097 | 0 |
| base_modern | 1 | 0 | 14 | 126 / 2141 | 0.129 | 0 |
| base_modern_1280 | 0 | 0 | 15 | 88 / 2131 | 0.129 | 0 |
| hard | 0 | 0 | 11 | 23 / 2130 | 0.097 | 0 |
| kd | 1 | 0 | 12 | 13 / 1974 | 0.078 | 0 |

Search each training document separately for nonempty raw continuations and complete prompt-output strings. Exact hits include trivial short outputs. Extend case-folded whitespace trigram matches for longest spans in words and count distinct eight-grams per completion. Jaccard uses word trigram sets. The suite cannot establish privacy, originality or the absence of paraphrased memorisation.

Evidence · [overlap](../results/overlap.json) · [generation](../results/generation.json)

## Domain shift under the same tokenizer

The V2 story decoders never trained on drama. This exploratory test scores 357 held-out Tiny Shakespeare passages (46,883 UTF-8 bytes) from the separate historical split. The V1 drama experiments used different models. All rows here retain the story BPE and use the same document scoring routine.

| Checkpoint | Story PPL | Drama PPL | Story BPB | Drama BPB |
| --- | --- | --- | --- | --- |
| scale_nano | 23.144 | 996.13 | 1.160 | 4.018 |
| scale_small | 14.504 | 890.71 | 0.987 | 3.953 |
| base_classic_1280 | 11.630 | 824.09 | 0.906 | 3.908 |
| base_modern_1280 | 9.672 | 816.97 | 0.838 | 3.903 |
| scale_large | 10.359 | 975.58 | 0.863 | 4.006 |
| base_classic | 5.380 | 605.04 | 0.621 | 3.728 |
| base_modern | 5.116 | 586.03 | 0.603 | 3.710 |
| long_large | 4.458 | 678.61 | 0.552 | 3.795 |

![Domain shift under the same tokenizer](../figures/domain.png)

Modern Base scored 586.03 drama PPL versus 5.12 on stories. The first five rows give a matched 10,485,760-target comparison. The last rows use their own development-selected exposures. Domain differences include vocabulary, syntax, document length and dialogue format. A domain gap alone cannot isolate training-set memorisation.

V1 used the drama source for separate experiments. This follow-up should be interpreted as a transfer check for the V2 story weights, not an entirely untouched benchmark across the project. An independently sampled natural text corpus and multiple seeds would strengthen this analysis.

Evidence · [domain](../results/domain.json) · [corpus](../results/corpus.json)

## Conclusions and limitations

### The main result

Under a matched number of parameters and training targets, the Modern package gave better held-out predictions on this story distribution. It cost more elapsed time and allocated memory. Which checkpoint to use depends on the resource constraint. The Classic model remained competitive in latency and its V1 predecessor scored similarly when evaluated on the new documents.

### Negative and inconclusive results

The best early Nano variant was simpler than the full package. Single-change results for RMSNorm and the gate did not improve early development loss. Batch-one cache performance remained weak. KD required additional teacher work with an uncertain effect. More addressable positions did not demonstrate reliable retrieval. An absolute sensitivity rule failed to assign any INT8 matrices.

### Limits of inference

One Base training pair, one GPU, repeated sampling of a synthetic corpus, short ablations and no human ratings constrain generalisation. Three seeds allow a dispersion estimate at Nano scale, with considerable uncertainty. Repeated templates may affect the bootstrap. Screening is approximate. The exploratory additions used the already opened evaluation pool, so they require independent confirmation.

### Future work and reproduction

Repeat the Base comparison over independent paired training seeds, specify a time-matched endpoint, test broader text and compare device kernels under real request arrivals. Extend scaling coverage beyond 10.49M across sizes and train a supervised retrieval control with disjoint bindings. The 250M Modern Large and 250M to 500M XL outcomes are unmeasured.

See reproduce.md for installation, verification, fresh-corpus preparation and recovery. The protocol and extension notes separate planned and secondary questions. The student set the objectives. Codex assisted substantially with software, execution, analysis and writing. The work has not undergone peer review.

Evidence · [paired](../results/paired.json) · [runs](../results/runs.json) · [quality](../results/quality.json) · [crossover](../results/crossover.json) · [sensitivity](../results/sensitivity.json)

## References

1. Vaswani et al. (2017). [Attention Is All You Need](https://arxiv.org/abs/1706.03762).

2. Su et al. (2021). [RoFormer: Enhanced Transformer with Rotary Position Embedding](https://arxiv.org/abs/2104.09864).

3. Zhang and Sennrich (2019). [Root Mean Square Layer Normalization](https://arxiv.org/abs/1910.07467).

4. Shazeer (2020). [GLU Variants Improve Transformer](https://arxiv.org/abs/2002.05202).

5. Ainslie et al. (2023). [GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints](https://arxiv.org/abs/2305.13245).

6. Shazeer (2019). [Fast Transformer Decoding: One Write-Head is All You Need](https://arxiv.org/abs/1911.02150).

7. Hinton, Vinyals and Dean (2015). [Distilling the Knowledge in a Neural Network](https://arxiv.org/abs/1503.02531).

8. Touvron et al. (2023). [LLaMA: Open and Efficient Foundation Language Models](https://arxiv.org/abs/2302.13971).

9. Eldan and Li (2023). [TinyStories: How Small Can Language Models Be and Still Speak Coherent English?](https://arxiv.org/abs/2305.07759).

10. Frantar et al. (2022). [GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers](https://arxiv.org/abs/2210.17323).
