"""Controlled CUDA latency study. Fixed input tokens decouple speed from sampling."""

import time
from statistics import median

import numpy as np
import torch

from evaluate import bench as replay
from src.generation import load as v1_load

from .corpus import ROOT
from .model import Static
from .train import load, write


def prefix(batch, length):
    data = np.memmap(ROOT / "dev.bin", mode="r", dtype="<u2")
    ids = np.stack([data[i * 2048 : i * 2048 + length] for i in range(batch)])
    return torch.tensor(ids.astype("int64"), device="cuda")


def forward(m, x, past, mode):
    if mode == "full":
        return m(x, fast=True, last=True)[0], None
    if mode == "v1":
        z, state, _ = m(x if past is None else x[:, -1:], past, fast=True, last=True)
    else:
        inp = x if past is None else x[:, -1:]
        if mode == "static" and past is None:
            past = Static(m.c.context)
        z, state, _ = m(inp, past, fast=True, last=True, legacy=mode == "legacy")
    return z, state


def cache_bytes(past):
    if past is None:
        return 0
    pairs = past.buffers.values() if isinstance(past, Static) else past
    return sum(t.numel() * t.element_size() for pair in pairs for t in pair)


def pct(x, p):
    return float(np.percentile(x, p))


@torch.inference_mode()
def measure(m, ids, mode, steps=16, repeats=5):
    # Capacity H here means the largest prefix processed, including decode inputs.
    b, h = ids.shape
    start = h - steps
    assert start >= 1
    device = ids.device
    reference = m(ids, fast=True)[0][:, start - 1 :].float()

    def trial(check=False):
        cache = None
        stamps = [torch.cuda.Event(enable_timing=True) for _ in range(steps + 3)]
        stamps[0].record()
        z, cache = forward(m, ids[:, :start], None, mode)
        stamps[1].record()
        z.argmax(-1)
        stamps[2].record()
        if check:
            predictions = [z]
        host = time.perf_counter()
        for i in range(steps):
            z, cache = forward(m, ids[:, : start + i + 1], cache, mode)
            z.argmax(-1)
            stamps[i + 3].record()
            if check:
                predictions.append(z)
        submitted = (time.perf_counter() - host) * 1000 / steps
        torch.cuda.synchronize(device)
        if check:
            got = torch.cat(predictions, 1).float()
            err = (got - reference).abs().max().item()
            tol = {torch.float32: 5e-4, torch.float16: 0.05, torch.bfloat16: 0.5}[
                m.token.weight.dtype
            ]
            torch.testing.assert_close(got, reference, atol=tol, rtol=1e-4)
            return err, float((got.argmax(-1) == reference.argmax(-1)).float().mean())
        return dict(
            prefill=stamps[0].elapsed_time(stamps[1]),
            first=stamps[0].elapsed_time(stamps[2]),
            decode=[a.elapsed_time(b) for a, b in zip(stamps[2:-1], stamps[3:])],
            wall_ms=stamps[0].elapsed_time(stamps[-1]),
            host_submit_ms=submitted,
            cache_bytes=cache_bytes(cache),
        )

    error, agree = trial(True)
    trial()
    torch.cuda.reset_peak_memory_stats()
    rows = [trial() for _ in range(repeats)]
    peak = torch.cuda.max_memory_allocated() / 2**20
    decode = [x for row in rows for x in row["decode"]]
    return dict(
        mode=mode,
        batch=b,
        length=h,
        prompt=start,
        steps=steps,
        first_ms=median(r["first"] for r in rows),
        prefill_ms=median(r["prefill"] for r in rows),
        decode_ms=median(decode),
        p95_ms=pct(decode, 95),
        host_submit_ms=median(r["host_submit_ms"] for r in rows),
        tokens_s=1000 * b * steps / median(sum(r["decode"]) for r in rows),
        end_to_end_tps=1000 * b * (steps + 1) / median(r["wall_ms"] for r in rows),
        peak_mib=peak,
        kv_bytes=rows[0]["cache_bytes"],
        max_abs=error,
        argmax_agreement=agree,
        trials=rows,
    )


@torch.inference_mode()
def profile(m, mode):
    x = prefix(1, 128)
    _, cache = forward(m, x[:, :120], None, mode)
    torch.cuda.synchronize()
    # CPU dispatch counts include tensor factories and kernel launches, not GPU time.
    with torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CPU], profile_memory=True
    ) as p:
        for i in range(8):
            _, cache = forward(m, x[:, : 121 + i], cache, mode)
    return {
        e.key: dict(calls=e.count, self_cpu_us=e.self_cpu_time_total)
        for e in p.key_averages()
        if e.key.startswith("aten::")
    }


def main():
    torch.set_num_threads(3)
    rows = []
    prof = {}
    for name in ["v1", "base_classic", "base_modern", "ctx_512", "ctx_1024", "xl"]:
        m = v1_load("base", "cuda") if name == "v1" else load(name)
        modes = (
            ["full", "v1"] if name == "v1" else ["full", "legacy", "dynamic", "static"]
        )
        if name == "v1":
            write("replay", [replay(m, 224, v, True, reps=5) for v in (False, True)])
        lengths = (
            [32, 64, 128, 256]
            if m.c.context == 256
            else [256, 512] + ([1024] if m.c.context > 512 else [])
        )
        for b in (1, 4):
            for h in lengths:
                ids = prefix(b, h)
                for mode in modes:
                    row = measure(m, ids, mode)
                    rows.append(dict(model=name, **row))
                    print(name, b, h, mode, round(row["tokens_s"]), flush=True)
                write("cache", rows)
        if name in ("v1", "base_classic", "base_modern"):
            prof[name] = {mode: profile(m, mode) for mode in modes}
            write("profile", prof)
        del m
        torch.cuda.empty_cache()
    write("crossover", crossovers(rows))


def crossovers(rows):
    out = []
    for name, b in sorted({(r["model"], r["batch"]) for r in rows}):
        subset = [r for r in rows if r["model"] == name and r["batch"] == b]
        full = {r["length"]: r["tokens_s"] for r in subset if r["mode"] == "full"}
        for mode in sorted({r["mode"] for r in subset} - {"full"}):
            ratios = {
                r["length"]: r["tokens_s"] / full[r["length"]]
                for r in subset
                if r["mode"] == mode
            }
            out.append(
                dict(
                    model=name,
                    batch=b,
                    mode=mode,
                    first_win=next((n for n in sorted(ratios) if ratios[n] > 1), None),
                    ratios=ratios,
                )
            )
    return out


if __name__ == "__main__":
    main()
