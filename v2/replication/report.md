# AakanshGPT V2.1 · Three Base seeds and longer runs

[Protocol](protocol.md) · [Reproduction](reproduce.md) · [Model card](MODEL_CARD.md) · [Results](results)

## Does Modern improve Base across seeds?

Modern reached lower confirmation loss in 3 of three matched pairs. Its geometric mean perplexity change was -4.99%. Mean training time changed by +39.0% on this RTX 4050 laptop.

![Does Modern improve Base across seeds?](figures/base.png)

| Seed | Classic PPL | Modern PPL | Loss change | Classic min | Modern min |
| --- | --- | --- | --- | --- | --- |
| 42 | 5.3095 | 5.0556 | -0.04900 | 12.59 | 18.67 |
| 71 | 5.3066 | 5.0510 | -0.04936 | 12.84 | 18.39 |
| 113 | 5.3117 | 5.0265 | -0.05519 | 15.01 | 19.14 |

Modern minus Classic averaged -0.05118 nats per token (sample SD 0.00347). The 95% paired t interval was [-0.05981, -0.04255]. It assumes approximately normal independent seed differences. With two degrees of freedom that assumption is hard to assess.

Resampling stories instead, the 95% paired interval was [-0.05348, -0.04888]. This holds the six fitted models fixed. The two intervals answer different questions.

Seed 42 came from V2.0. Seeds 71 and 113 change initialization and window order together. The Modern package combines rotary positions, RMSNorm, SwiGLU, grouped queries and bias removal. These pairs cannot isolate individual components.

Evidence · [comparison](results/comparison.json) · [scores](results/scores.json) · [ledger](results/ledger.json)

## Large and XL at the same target count

![Large and XL at the same target count](figures/curves.png)

| Model | Params | Context | Best step | Final PPL | Best-dev PPL |
| --- | --- | --- | --- | --- | --- |
| Large Classic | 30,600,704 | 256 | 30,208 | 4.3888 | 4.3859 |
| Large Modern | 30,639,616 | 256 | 28,672 | 4.4228 | 4.4238 |
| XL | 50,481,216 | 512 | 25,600 | 4.4206 | 4.3694 |

Large used identical training windows and context 256. On confirmation stories the final Modern minus Classic loss was +0.00772 nats per token. The paired story interval was [+0.00383, +0.01149]. Both models used seed 42, so this gives no estimate of training variance.

XL continued from update 256 to 30,720. Its lowest development loss occurred at step 25,600. The table scores both endpoints on confirmation stories. Release files use the final update.

Scoring the same final XL weights in 256-token chunks gave PPL 4.5821, compared with 4.4206 at 512. This changes available history at evaluation. Training context, window starts and architecture still differ from Large.

Evidence · [scores](results/scores.json) · [large_modern](results/large_modern.json) · [xl](results/xl.json) · [ledger](results/ledger.json)

## How checkpoint choice affects the result

Perplexity on both test sets. Final refers to the fixed last update. Selected uses the lowest development loss observed during training. The original stories were already scored in V2.0.

| Model | New final | New selected | Original final | Original selected |
| --- | --- | --- | --- | --- |
| Base Classic 42 | 5.3095 | 5.3095 | 5.3800 | 5.3800 |
| Base Modern 42 | 5.0556 | 5.0556 | 5.1158 | 5.1158 |
| Base Classic 71 | 5.3066 | 5.3066 | 5.3583 | 5.3583 |
| Base Modern 71 | 5.0510 | 5.0510 | 5.1063 | 5.1063 |
| Base Classic 113 | 5.3117 | 5.3117 | 5.3706 | 5.3706 |
| Base Modern 113 | 5.0265 | 5.0265 | 5.0837 | 5.0837 |
| Large Classic | 4.3888 | 4.3859 | 4.4583 | 4.4581 |
| Large Modern | 4.4228 | 4.4238 | 4.4912 | 4.4959 |
| XL | 4.4206 | 4.3694 | 4.4992 | 4.4429 |

### Two sets of 1,024 stories

The confirmation set contains 239,132 content tokens and the original test contains 244,477. We used the next 2,048 shuffled candidates from the pinned TinyStories prefix. Screening against all earlier splits and candidates removed 37 exact matches. An approximate five-word overlap screen flagged no additional near copies. It can miss paraphrases.

Each story starts with a delimiter. Subsequent chunks start with the preceding token. Score each content token once and exclude padding and terminal delimiters. Perplexity is the exponential of total negative log likelihood divided by content tokens.

For each of 5,000 bootstrap draws we resampled whole story indices with replacement across both arms, averaging Base loss sums over seeds before dividing by the sampled token count. The reported bounds are the 2.5th and 97.5th percentiles.

Evidence · [scores](results/scores.json) · [comparison](results/comparison.json) · [confirmation](results/confirmation.json) · [corpus](results/corpus.json)

## Training cost and decoding speed

| Model | Train min | Train ID/s | Peak MiB | Full | Dynamic | Static |
| --- | --- | --- | --- | --- | --- | --- |
| Base Classic 42 | 12.6 | 133,243 | 1,491 | 331.0 | 292.6 | 286.1 |
| Base Modern 42 | 18.7 | 89,866 | 1,896 | 144.5 | 138.5 | 140.8 |
| Base Classic 71 | 12.8 | 130,637 | 1,448 | 319.9 | 289.5 | 283.3 |
| Base Modern 71 | 18.4 | 91,240 | 1,749 | 145.0 | 143.0 | 141.6 |
| Base Classic 113 | 15.0 | 111,798 | 1,448 | 327.5 | 289.5 | 285.0 |
| Base Modern 113 | 19.1 | 87,655 | 1,749 | 145.4 | 141.1 | 141.4 |
| Large Classic | 72.3 | 58,031 | 2,387 | 243.4 | 200.8 | 190.4 |
| Large Modern | 101.7 | 41,236 | 3,003 | 100.2 | 98.2 | 96.1 |
| XL | 149.4 | 28,083 | 3,270 | 76.1 | 75.3 | 73.9 |

The last three columns show FP32 decode tokens per second at batch one, with a 240-token prompt and 16 forced steps. Each path passed a logit comparison before warmup and five timed trials. Full recomputes the prefix. Dynamic grows a key/value cache. Static preallocates it. Small timing differences can reflect laptop power and host load.

Five new fits and the XL continuation added 903,872,512 targets and 5.25 training hours. Cumulative V2 totals are 50 fits, 1,474,297,856 targets and 7.14 hours. The original pilot counts once. Timings exclude downtime and discarded progress after interruptions.

Training used BF16 autocast, AdamW, 8,192 targets per step and cosine decay. The queue restored Modern Base seed 113 at step 6,656 and Modern Large at 4,608. The reported peak is framework allocation during each fit.

### Scope and authorship

TinyStories is synthetic English fiction. Models can repeat training phrases and have no instruction tuning or factual guarantees. The 56 shared prompts per model support inspection only. No human preference study was performed.

Aakansh specified the objectives. OpenAI Codex substantially assisted with design, implementation, training, analysis and writing. Independent student research without peer review. See the project repository for the protocol, references and verification commands.

Evidence · [runtime](results/runtime.json) · [ledger](results/ledger.json) · [generation](results/generation.json)
