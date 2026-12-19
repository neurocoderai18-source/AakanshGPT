"""Time warmed synthetic optimizer steps before selecting budgets."""

import json
import time
from pathlib import Path

import torch

from train import loss
from v2.model import SHAPES, Decoder, config


def probe(size, variant, native=False):
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    torch.manual_seed(123)
    c = config(size, variant)
    c.native_gqa = native
    m = Decoder(c).cuda()
    opt = torch.optim.AdamW(m.parameters(), fused=True)
    n = 4096 if size == "xl" else 8192
    x = torch.randint(4096, (n // c.context, c.context + 1), device="cuda")
    for i in range(25):
        if i == 5:
            torch.cuda.synchronize()
            start = time.perf_counter()
        opt.zero_grad(set_to_none=True)
        y = loss(m, x, True)
        y.backward()
        opt.step()
    torch.cuda.synchronize()
    return dict(
        size=size,
        variant=variant,
        params=c.count(),
        config=vars(c),
        batch=n,
        tokens_s=20 * n / (time.perf_counter() - start),
        peak_mib=torch.cuda.max_memory_allocated() / 2**20,
    )


if __name__ == "__main__":
    import sys

    native = "--native" in sys.argv
    rows = []
    for size in SHAPES:
        for family in ("classic", "modern"):
            row = probe(size, family, native)
            print(
                size, family, round(row["tokens_s"]), round(row["peak_mib"]), flush=True
            )
            rows.append(row)
            Path(
                "v2/results/probe_native.json" if native else "v2/results/probe.json"
            ).write_text(json.dumps(rows, indent=2))
