# V2.1 protocol

Continue the existing Modern XL trial from step 256 to the original 30,720 updates. With 8,192 labels per update the final budget is 251,658,240. Fit Modern Large to the identical schedule and order used for Classic Large, with 256 positions. Compare XL descriptively because its 512-position inputs and shapes differ. Preserve V2.0 as an immutable baseline.

Include the original seed 42 Base pair and train both families again for seeds 71 and 113. Each arm uses exactly 12,288 updates, context 256 and 100,663,296 labels. Use the original AdamW configuration, BF16 autocast, independent order generators, clipping, warmup, cosine horizon and validation cadence. Reverse family order on seed 71. Hold the training and validation streams fixed. Check planned starts, histories and model configurations before pairing.

Report both the fixed final step and the lowest-development-loss checkpoint, regardless of direction. Primary endpoint for the seed experiment is the paired change in token-weighted loss at the final update. Use three seed-level differences to compute mean, sample SD, individual effects and a conditional t interval with two degrees of freedom. The model seeds and order seeds vary together. Do not treat individual test tokens as independent fits.

Score the original V2 final stories for continuity and reserve a second, disjoint 1,024-story slice for confirmation. Screen against existing splits and the original evaluation pool. Do not tune on either test set. Distinguish within-test variability from variation across training seeds. Measure system costs and retain negative outcomes. No inference path changes during training.
