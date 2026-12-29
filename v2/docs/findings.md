### Quality improved at a cost

The Modern Base model assigned higher probability to the final stories overall. Both models processed the same 100,663,296 targets. Modern needed about 48% longer on this laptop. The paired interval covers document sampling for this one training seed.

### The early advantage was concentrated in the RoPE variants

RoPE alone had the lowest mean development loss in the short Nano comparison. Adding RMSNorm or SwiGLU alone raised it. Each change also alters the parameter allocation.

### Reducing memory did not guarantee a faster decoder

Modern halves the persistent KV elements per position. At batch one, neither optimized cache beat recomputation for either Base model in the measured sweep. Distillation took over twice as long and its paired loss interval spanned zero. The 1,024-token run supported longer inputs without demonstrating reliable association recall.
