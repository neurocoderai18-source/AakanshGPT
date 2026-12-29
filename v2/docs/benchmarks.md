# Measurement guide

## Three routes to a timing

| File | Workload | Appropriate question |
|---|---|---|
| [audit](../results/audit.json) | Recomputed V1 rates from saved greedy trials | Were the published rates arithmetically consistent? |
| [replay](../results/replay.json) | Reran V1 224-ID greedy generation on the original Base | Does the original ordering recur? |
| [cache](../results/cache.json) | FP32 forced continuation sweep with controlled history | How do implementation, batch and prefix affect model latency? |
| [profile](../results/profile.json) | CPU operator activity for eight decode steps | Which tensor operations disappeared? |
| [launch](../results/launch.json) | Fixed inputs and buffer addresses, paired eager and CUDA Graph trials | How much can eliminating repeated host submission matter here? |
| [context timings](../results/context_timings.json) | Fixed FF width at each supported Nano context | How do lengths change latency with a common width? |
| [short decode](../results/short_decode.json) | Three trials at 64 terminal IDs, static path | How fast do student and ablation models process the same forced trace? |

## What to compare

Use [cache.py](../cache.py) and filter on model, length and batch before comparing modes. Prefix IDs come from development data. Length is the last prefix evaluated. A length of 256 starts with 240 IDs and adds 16 fixed IDs one at a time. The scores include a device argmax. No text goes back to the CPU in the decode loop. Trials use identical inputs and FP32. Check the persisted shape and model label before comparing rows.

- **full** recomputes all hidden states, projecting only the final hidden position to the vocabulary.
- **v1** runs the original dynamic V1 code including historical masking.
- **legacy** is a V2 control with dynamic concatenation and a new triangle even for one incoming query.
- **dynamic** avoids that redundant triangle and still concatenates K and V along time.
- **static** inserts slices into capacity-sized layer buffers. Logical bytes count all reserved slots.
- **Grouped attention** occurs in the Modern, context and XL decoders independently of the storage path. Keys and values are stored compactly, then expanded for the selected SDPA backend. These decoders also change other components, so comparing them to Classic cannot isolate GQA latency.

Two warmups precede five measured trials. The first warmup compares all prediction logits to a complete pass, with FP32 absolute tolerance 0.0005 and relative tolerance 0.0001. The separate FP16/BF16 compression timing permits absolute tolerances 0.05/0.5 and the same relative tolerance. Numerical tolerances apply within the same model and arithmetic type. Agreement with the original FP32 checkpoint is a separate quality metric.

| Quantity | Definition |
|---|---|
| prefill_ms | Median device interval from prompt submission to logits |
| first_ms | Median through the first device argmax, excluding text encoding and network |
| decode_ms / p95_ms | Median and 95th percentile over all 80 individual decode intervals |
| tokens_s | 1,000 × batch × 16 / median total decode milliseconds |
| end_to_end_tps | Includes prefill and counts its prediction too |
| host_submit_ms | Host time in the submission loop per step, including possible driver waits |
| kv_bytes | Tensor elements × element size for the final cache, excluding scratch |
| peak_mib | Maximum live framework allocation, including weights and reference tensors |
| max_abs / argmax_agreement | Numerical check over first and subsequent predictions |

CUDA events delimit work on the execution stream. Timing can include idle gaps. A synchronization follows the trial. The profiler counts dispatched operators, with self CPU time in microseconds. Neither counter separately measures Python overhead or GPU kernel duration. The single-query mask changes both allocation and potential kernel choice. Static storage exchanges concatenation for slice writes. Host synchronization, launch volume, tensor sizes and attention backend can interact.

The [crossover table](../results/crossover.json) reports the first tested length where the throughput ratio exceeds one. A null means no observed win. Isolated wins can reverse. Short measurements, fixed test order and changing laptop conditions limit precision. Compare the raw trials before generalizing.

## Quality and compute

[Scaling](../results/scaling.json) uses exact milestones and the original LR horizon. The 6 × parameters × targets estimate is for dense training products only. It excludes quadratic attention, teacher passes and optimizer updates. Actual student times include teacher inference. Development losses use 32,768 packed targets. [Test scores](../results/quality.json) exclude padding and EOD targets, reset story context and record the selected exposure. [Paired estimates](../results/paired.json) use common story indices with replacement, preserving token weights.

The [compression study](../results/compression.json) measures serialized payload bytes, including format overhead, and scores the reloaded model. Runtime names denote actual floating-point arithmetic. No native integer execution was tested. The field agreement compares predictions to the FP32 reference. The field argmax_agreement evaluates cache consistency for that same quantised model.

## Rebuild

See [reproduce.md](reproduce.md) for prerequisites. With all models installed locally, use separate runs of `python -m v2.cache`, `python -m v2.replay_graph`, `python -m v2.context`, `python -m v2.quant` or `python -m v2.summary` to regenerate the corresponding records. A new timing run replaces its own JSON. Use an isolated checkout when comparing to published values.
