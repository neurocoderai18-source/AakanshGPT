"""Short training probe, including backward pass and optimizer."""

import json
import time

import torch
from torch.nn import functional as F

from src.model import GPT, SIZES, Config


def probe(size):
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    torch.manual_seed(42)
    m = GPT(Config(*SIZES[size])).cuda()
    opt = torch.optim.AdamW(m.parameters(), fused=True)
    x = torch.randint(4096, (32, 257), device="cuda")
    for i in range(35):
        if i == 5:
            torch.cuda.synchronize()
            start = time.perf_counter()
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", torch.bfloat16):
            z = m(x[:, :-1], fast=True)[0]
            loss = F.cross_entropy(z.flatten(0, 1), x[:, 1:].flatten())
        loss.backward()
        opt.step()
    torch.cuda.synchronize()
    return dict(
        tokens_s=30 * 8192 / (time.perf_counter() - start),
        peak_MiB=torch.cuda.max_memory_allocated() / 2**20,
    )


if __name__ == "__main__":
    results = {s: probe(s) for s in ("nano", "base", "small")}
    open("results/probe.json", "w").write(json.dumps(results, indent=2))
