"""Run from the repository root. Progress is committed at validation boundaries."""

import argparse
import json
import math
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from src.generation import stream
from src.model import GPT, SIZES, Config
from src.tokenizer import Tokenizer


def data(tag, split, device):
    arr = np.memmap(f"data/{tag}.{split}.bin", mode="c", dtype="<u2")
    return torch.from_numpy(arr).to(device=device, dtype=torch.int32)


def loss(model, batch, amp):
    with torch.autocast("cuda", torch.bfloat16, enabled=amp):
        z = model(batch[:, :-1], fast=True)[0]
        return F.cross_entropy(z.flatten(0, 1), batch[:, 1:].long().flatten())


def save(state, path):
    tmp = path.with_suffix(".tmp")
    torch.save(state, tmp)
    tmp.replace(path)


def rate(step, total):
    warm = min(200, max(1, total // 10))
    if step <= warm:
        return 0.0006 * step / warm
    return 0.0006 * (0.55 + 0.45 * math.cos(math.pi * (step - warm) / (total - warm)))


def train(
    size="nano",
    steps=1000,
    name=None,
    tag="bpe",
    seed=42,
    context=256,
    heads=None,
    resume=False,
    interval=100,
    batch=8192,
    device=None,
    stop=None,
):
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    gpu = device == "cuda"
    amp = gpu and torch.cuda.is_bf16_supported()
    torch.manual_seed(seed)
    torch.set_num_threads(4)
    if gpu:
        torch.cuda.reset_peak_memory_stats()
    tok = Tokenizer.load(f"data/{tag}.json")
    c = Config(*SIZES[size], context=context, vocab=tok.size)
    c.heads = heads or c.heads
    run = name or size
    for folder in ("results", "checkpoints"):
        Path(folder).mkdir(exist_ok=True)
    latest = Path(f"checkpoints/{run}.pt")
    log = Path(f"results/{run}.json")
    spec = dict(config=asdict(c), steps=steps, batch=batch, seed=seed, tag=tag, amp=amp)
    if latest.exists() and not resume:
        raise ValueError("Choose another --name or use --resume")
    m = GPT(c).to(device)
    opt = torch.optim.AdamW(
        m.parameters(), weight_decay=0.1, betas=(0.9, 0.95), fused=gpu
    )
    train_ids = data(tag, "train", device)
    valid = data(tag, "valid", device)
    assert batch % context == 0
    n = batch // context
    offsets = torch.arange(context + 1, device=device)
    micro = min(n, 8192 // context)
    assert n % micro == 0
    best = float("inf")
    start_step = 0
    elapsed = 0
    prompt = "Once upon a time"

    def sample():
        m.eval()
        return prompt + "".join(stream(m, tok, prompt, limit=60))

    stats = dict(
        **spec,
        params=c.count(),
        device=torch.cuda.get_device_name() if gpu else "cpu",
        history=[],
        samples={},
    )
    if resume:
        s = torch.load(latest, map_location="cpu", weights_only=True)
        if spec != s["spec"]:
            raise ValueError("Resume requires identical run settings")
        m.load_state_dict(s["model"])
        opt.load_state_dict(s["opt"])
        stats = s["stats"]
        row = stats["history"][-1]
        start_step, elapsed, best = row["step"], row["seconds"], s["best"]
        torch.set_rng_state(s["rng"])
        if gpu:
            torch.cuda.set_rng_state(s["cuda"])
        del s
    else:
        stats["samples"]["0"] = sample()
    t0 = time.perf_counter()
    acc = torch.zeros((), device=device)
    count = 0
    for step in range(start_step + 1, (stop or steps) + 1):
        m.train()
        for group in opt.param_groups:
            group["lr"] = rate(step, steps)
        idx = torch.randint(len(train_ids) - context, (n, 1), device=device) + offsets
        x = train_ids[idx]
        while True:
            opt.zero_grad(set_to_none=True)
            total = 0
            try:
                for chunk in x.split(micro):
                    cost = loss(m, chunk, amp) * (len(chunk) / n)
                    cost.backward()
                    total = total + cost.detach()
                break
            except torch.cuda.OutOfMemoryError:
                if micro == 1 or micro % 2:
                    raise
                micro //= 2
                print("Retry with microbatch", micro, flush=True)
                opt.zero_grad(set_to_none=True)
                torch.cuda.empty_cache()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()
        acc += total
        count += 1
        if step % interval == 0 or step in (steps, stop):
            m.eval()
            with torch.no_grad():
                val = (
                    torch.stack(
                        [
                            loss(
                                m,
                                valid[i : i + 4097].unfold(0, context + 1, context),
                                amp,
                            )
                            for i in range(0, 32768, 4096)
                        ]
                    )
                    .mean()
                    .item()
                )
            if not math.isfinite(val):
                raise ArithmeticError("Nonfinite validation")
            seconds = elapsed + time.perf_counter() - t0
            row = dict(
                step=step,
                tokens=step * batch,
                train=acc.item() / count,
                valid=val,
                ppl=math.exp(val),
                lr=rate(step, steps),
                seconds=seconds,
                tokens_s=step * batch / seconds,
                peak_MiB=torch.cuda.max_memory_allocated() / 2**20 if gpu else None,
                micro=micro,
            )
            stats["history"].append(row)
            if step in (interval, steps // 2, steps):
                stats["samples"][str(step)] = sample()
            state = dict(model=m.state_dict(), config=asdict(c), step=step, tag=tag)
            if val < best:
                best = val
                stats["best_step"] = step
                save(state, Path(f"checkpoints/{run}.best.pt"))
            save(
                dict(
                    **state,
                    spec=spec,
                    stats=stats,
                    opt=opt.state_dict(),
                    best=best,
                    rng=torch.get_rng_state(),
                    cuda=torch.cuda.get_rng_state() if gpu else None,
                ),
                latest,
            )
            tmp = log.with_suffix(".tmp")
            tmp.write_text(json.dumps(stats, indent=2))
            tmp.replace(log)
            print(
                run,
                step,
                round(val, 4),
                round(row["tokens_s"]),
                "ETA s",
                round((steps - step) * batch / row["tokens_s"]),
                flush=True,
            )
            acc.zero_()
            count = 0
    return stats


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--size", choices=SIZES, default="nano")
    p.add_argument("--tag", choices=["bpe", "char", "shakespeare"], default="bpe")
    p.add_argument("--name")
    for key, default in dict(
        steps=1000,
        context=256,
        heads=None,
        seed=42,
        interval=100,
        batch=8192,
        stop=None,
    ).items():
        p.add_argument("--" + key, type=int, default=default)
    p.add_argument("--resume", action="store_true")
    train(**vars(p.parse_args()))
