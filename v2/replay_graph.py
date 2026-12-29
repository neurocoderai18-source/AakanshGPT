"""Isolate dispatch effects under identical fixed shapes. No sampler, no host reads in a trial."""

import time
from statistics import median

import torch

from .cache import forward, prefix
from .train import load, write


@torch.inference_mode()
def run(m, ids, mode, steps=16):
    # Prefill is excluded. A trial always starts from the same immutable dynamic prefix.
    start = ids.size(1) - steps
    _, initial = forward(m, ids[:, :start], None, mode)

    def trace():
        past = initial
        predictions = []
        for i in range(steps):
            z, past = forward(m, ids[:, : start + 1 + i], past, mode)
            predictions.append(z.argmax(-1))
        return torch.cat(predictions, 1)

    expected = m(ids)[0][:, -steps:].argmax(-1)
    for _ in range(3):
        eager = trace()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    start_time = time.perf_counter()
    with torch.cuda.graph(g, stream=torch.cuda.current_stream()):
        output = trace()
    torch.cuda.synchronize()
    capture_ms = 1000 * (time.perf_counter() - start_time)

    def replay():
        g.replay()
        return output

    for _ in range(3):
        replay()
    torch.cuda.synchronize()
    torch.testing.assert_close(output, eager)
    match = float((output == expected).float().mean())
    trials = dict(eager=[], graph=[])
    for j in range(10):
        # Alternate execution order to reduce temperature drift.
        for k in list(trials)[:: (-1 if j % 2 else 1)]:
            func = trace if k == "eager" else replay
            a, b = (torch.cuda.Event(enable_timing=True) for _ in range(2))
            a.record()
            func()
            b.record()
            b.synchronize()
            trials[k].append(a.elapsed_time(b))
    return dict(
        mode=mode,
        length=ids.size(1),
        batch=ids.size(0),
        steps=steps,
        capture_ms=capture_ms,
        agreement=match,
        eager_tps=steps * 1000 / median(trials["eager"]),
        graph_tps=steps * 1000 / median(trials["graph"]),
        trials_ms=trials,
    )


def main():
    rows = []
    torch.set_num_threads(3)
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        for name in ("base_classic", "base_modern"):
            m = load(name)
            for h in (64, 256):
                x = prefix(1, h)
                for mode in ("full", "dynamic"):
                    row = dict(model=name, **run(m, x, mode))
                    print(name, h, mode, row["eager_tps"], row["graph_tps"])
                    rows.append(row)
            del m
    torch.cuda.synchronize()
    write("launch", rows)


if __name__ == "__main__":
    main()
