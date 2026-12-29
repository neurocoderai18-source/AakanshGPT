# Secondary analyses

After the first 38 fits and the planned evaluation, the following additions were specified. These are exploratory. The original Base pair, tokenizer, development choices, holdout and hyperparameters stay frozen.

* Complete the requested 30,720-step Classic Large schedule in its own directory of artifacts under a new run name. Compare to the other runs descriptively. This run has a different learning rate horizon and more tokens. Its initial steps overlap the short schedule.
* Evaluate the V1 Tiny Shakespeare test passages under the unchanged story BPE to quantify domain shift. The V2 models never fit drama. Include both exact Base scaling snapshots at 1,280 steps.
* The original absolute sensitivity threshold can select all INT4 matrices. Also protect exactly one family, the largest development loss increase among shared weights, attention and feedforward, with group INT8. Keep everything else identical. Report both policies irrespective of the direction of the effect.
* Use a second context check at exactly 416 hidden units for all four widths in time, keeping the original context runs visible. Reuse the original 256 run. The number of sampled windows still changes with context. Check fixed-width GQA at the same 512 hidden units as Classic Nano for all three seeds. This intentionally trades parameters for an isolated change.
* Replay identical 16-step forced CUDA traces with and without CUDA Graphs to investigate host launch overhead. Compare the full-prefix and mask-free dynamic paths at batch one and terminal lengths 64 and 256. Report capture cost separately. This is a diagnostic lower-overhead workload with fixed addresses and inputs, unsuitable as a direct measure of interactive sampling.
