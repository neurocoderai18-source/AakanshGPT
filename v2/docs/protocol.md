# Evaluation protocol

The paired Base comparison is the primary analysis. Fix the design before reading final outcomes.

- Fit both models from random weights with seed 42 and an independent CPU generator seeded 951 for window offsets. Sample 32 contiguous windows of 256 targets per update for 12,288 updates. Use one 8,192-target effective batch and the same optimizer and learning-rate schedule. Compare SHA-256 of the complete ordered start matrix. Identical data order does not imply identical initialization draws.
- Monitor the same first 32,768 targets from screened development documents. Keep the minimum-loss checkpoint for final scoring. Matched scaling points always use the exact step. If a selected checkpoint is earlier, disclose it separately.
- Report the eight Nano variants at three seeds, with paired final development differences to Classic. Feedforward widths change to compensate for other parameter differences, so individual contrasts are budget-matched bundles. A secondary fixed-width GQA comparison can help disentangle that change.
- Select mixed precision on development only. Freeze configuration before scoring 1,024 newly reserved stories. Do not change hyperparameters in response to test performance.
- Score each document beginning with an EOD input and excluding EOD targets. Reinitialize context after non-overlapping target chunks. The headline metric is total negative log probability divided by total content IDs. Resample paired whole documents for percentile intervals, preserving length weighting. A single checkpoint pair cannot estimate training-seed uncertainty.
- Preserve all generations from the fixed prompts under one sampler. Automatic diversity, overlap and accuracy are separate from human judgments. Do not expose raw stories. Preserve V1's original windows and denominators in a separate audit.
- Measure cache performance with identical prefix and continuation IDs for all paths. Separate teacher-forced timing from actual sampled generation. Negative or inconclusive findings remain in the results.
