"""Deterministic paired training. All V2 files live outside the V1 result tree."""

import argparse
import hashlib
import json
import math
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from src.generation import stream
from src.tokenizer import Tokenizer
from train import rate, save

from .corpus import OUT, ROOT, digest
from .model import VARIANTS, Config, Decoder, config

CK = Path("checkpoints/v2")
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
BATCH = 8192
CHECKS = (128, 640, 1280, 3200, 6400, 12288)


def write(name, obj):
    p = OUT / f"{name}.json"
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False))
    tmp.replace(p)


def read(name):
    return json.loads((OUT / f"{name}.json").read_text())


def load(name, device=DEVICE):
    obj = torch.load(CK / f"{name}.pt", map_location="cpu", weights_only=True)
    m = Decoder(Config(**obj["config"]))
    m.load_state_dict(obj["model"])
    return m.to(device).eval()


def paired_order(seed, steps, batch, t, length):
    # Isolating this generator prevents architecture-dependent random draws changing data.
    g = torch.Generator(device="cpu").manual_seed(seed + 909)
    return torch.randint(length - t, (steps, batch // t, 1), generator=g)


def objective(z, y, teacher=None, temp=2.0, alpha=0.5):
    logits = z.flatten(0, 1).float()
    ce = F.cross_entropy(logits, y.flatten().long())
    if teacher is None:
        return ce, ce
    soft = F.softmax(teacher.flatten(0, 1).detach().float() / temp, -1)
    kl = F.kl_div(F.log_softmax(logits / temp, -1), soft, reduction="batchmean")
    return (1 - alpha) * ce + alpha * temp**2 * kl, ce


def fit(
    name,
    size="nano",
    variant="classic",
    steps=256,
    seed=42,
    context=256,
    teacher=None,
    stop=None,
    interval=256,
    device=DEVICE,
    batch=BATCH,
    streams=None,
    hidden=None,
):
    CK.mkdir(exist_ok=True, parents=True)
    OUT.mkdir(exist_ok=True, parents=True)
    gpu = device == "cuda"
    amp = gpu and torch.cuda.is_bf16_supported()
    torch.set_num_threads(3)
    if gpu:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    c = config(size, variant, context)
    if hidden is not None:
        c.hidden = hidden
    if batch % context or 4096 % context:
        raise ValueError("Use supported context and divisible batch")
    if streams is None:
        manifest = read("corpus")
        streams = []
        for key, path in [
            ("train", Path("data/bpe.train.bin")),
            ("dev", ROOT / "dev.bin"),
        ]:
            assert digest(path) == manifest[key]["sha256"]
            streams.append(
                torch.from_numpy(np.memmap(path, mode="c", dtype="<u2")).to(
                    device, dtype=torch.int32
                )
            )
    ids, valid = streams
    teacher_model = load(teacher, device) if teacher else None
    torch.manual_seed(seed)
    model = Decoder(c).to(device)
    opt = torch.optim.AdamW(
        model.parameters(), weight_decay=0.1, betas=(0.9, 0.95), fused=gpu
    )
    starts = paired_order(seed, steps, batch, context, len(ids))
    spec = dict(
        size=size,
        variant=variant,
        config=asdict(c),
        params=c.count(),
        seed=seed,
        steps=steps,
        batch=batch,
        interval=interval,
        teacher=teacher,
        bf16=amp,
        order_sha256=hashlib.sha256(starts.numpy().tobytes()).hexdigest(),
    )
    starts = starts.to(device)
    offsets = torch.arange(context + 1, device=device)
    n = batch // context
    micro = min(n, (4096 if size == "xl" or teacher else 8192) // context)
    log = dict(**spec, history=[], samples={}, best=None)
    path = CK / f"{name}.resume.pt"
    begin = 0
    elapsed = 0
    best = float("inf")
    tokenizer = Tokenizer.load("results/bpe.json")

    def sample():
        model.eval()
        prompt = "Once upon a time"
        return prompt + "".join(stream(model, tokenizer, prompt, limit=48))

    if path.exists():
        state = torch.load(path, map_location="cpu", weights_only=True)
        if state["spec"] != spec:
            raise ValueError(f"Existing schedule differs for {name}")
        log = state["log"]
        begin = log["history"][-1]["step"]
        if begin >= (stop or steps):
            write(name, log)
            return log
        best = state["best"]
        elapsed = log["history"][-1]["seconds"]
        micro = log["history"][-1]["micro"]
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        torch.set_rng_state(state["rng"])
        if gpu:
            torch.cuda.set_rng_state(state["cuda"])
        del state
    elif name.startswith("base_"):
        log["samples"]["0"] = sample()

    t0 = time.perf_counter()
    running = torch.zeros(2, device=device)
    count = 0

    def backward(x):
        opt.zero_grad(set_to_none=True)
        total = torch.zeros(2, device=device)
        for part in x.split(micro):
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
                soft = None
                if teacher_model is not None:
                    with torch.no_grad():
                        soft = teacher_model(part[:, :-1])[0]
                z = model(part[:, :-1])[0]
                loss, ce = objective(z, part[:, 1:], soft)
            weight = len(part) / len(x)
            (weight * loss).backward()
            total += weight * torch.stack((loss.detach(), ce.detach()))
        return total

    for step in range(begin + 1, min(stop or steps, steps) + 1):
        model.train()
        lr = rate(step, steps)
        opt.param_groups[0]["lr"] = lr
        x = ids[starts[step - 1] + offsets]
        while True:
            try:
                running += backward(x)
                break
            except torch.cuda.OutOfMemoryError:
                if micro == 1 or micro % 2:
                    raise
                micro //= 2
                opt.zero_grad(set_to_none=True)
                torch.cuda.empty_cache()
                print("retry", name, step, micro, flush=True)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        count += 1
        if step % interval and step not in (*CHECKS, steps, stop):
            continue
        model.eval()
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
            vals = []
            for part in (
                valid[:32769].unfold(0, context + 1, context).split(2048 // context)
            ):
                z = model(part[:, :-1])[0]
                vals.append(objective(z, part[:, 1:])[0])
            val = torch.stack(vals).mean().item()
        if not math.isfinite(val):
            raise ArithmeticError("Nonfinite validation")
        seconds = elapsed + time.perf_counter() - t0
        train_loss, train_ce = (running / count).tolist()
        row = dict(
            step=step,
            tokens=step * batch,
            lr=lr,
            train=train_ce,
            objective=train_loss,
            valid=val,
            ppl=math.exp(val),
            seconds=seconds,
            tokens_s=step * batch / seconds,
            peak_mib=torch.cuda.max_memory_allocated() / 2**20 if gpu else 0,
            micro=micro,
        )
        log["history"].append(row)
        snapshot = dict(config=asdict(c), step=step, model=model.state_dict())
        if step in CHECKS and size in ("base", "large", "xl") and steps > 1280:
            save(snapshot, CK / f"{name}_{step}.pt")
        if step in (steps, stop) or (name.startswith("base_") and step in CHECKS):
            log["samples"][str(step)] = sample()
        if val < best:
            best = val
            log["best"] = step
            save(snapshot, CK / f"{name}.pt")
        save(
            dict(
                **snapshot,
                log=log,
                spec=spec,
                best=best,
                optimizer=opt.state_dict(),
                rng=torch.get_rng_state(),
                cuda=torch.cuda.get_rng_state() if gpu else None,
            ),
            path,
        )
        write(name, log)
        print(
            name,
            step,
            round(val, 4),
            int(row["tokens_s"]),
            "remaining seconds",
            round(seconds * ((stop or steps) / step - 1)),
            flush=True,
        )
        running.zero_()
        count = 0
    return log


def phase(group):
    if group == "pilot":
        for v in ("classic", "modern"):
            fit("pilot_" + v, "small", v, steps=128, interval=64)
    if group == "principal":
        for v in ("classic", "modern"):
            fit("base_" + v, "base", v, steps=12288, interval=512)
    if group == "ablation":
        for seed in (42, 71, 113):
            for v in VARIANTS:
                fit(f"ab_{v}_{seed}", variant=v, seed=seed, steps=256, interval=128)
    if group == "scale":
        for size in ("nano", "small", "large"):
            fit("scale_" + size, size, "classic", steps=12288, stop=1280, interval=512)
    if group == "student":
        for teach in (None, "base_modern"):
            fit(
                "kd" if teach else "hard",
                "small",
                "classic",
                steps=640,
                teacher=teach,
                interval=128,
            )
    if group == "context":
        for t in (128, 256, 512, 1024):
            fit(f"ctx_{t}", "nano", "modern", context=t, steps=256, interval=128)
    if group == "controls":
        for t in (128, 512, 1024):
            fit(
                f"fixed_ctx_{t}",
                "nano",
                "modern",
                context=t,
                steps=256,
                interval=128,
                hidden=416,
            )
        for seed in (42, 71, 113):
            fit(
                f"fixed_gqa_{seed}",
                "nano",
                "gqa",
                seed=seed,
                steps=256,
                interval=128,
                hidden=512,
            )
    if group == "flagship":
        fit("xl", "xl", "modern", steps=30720, stop=256, context=512, interval=512)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument(
        "phase",
        choices=[
            "pilot",
            "principal",
            "scale",
            "ablation",
            "student",
            "context",
            "flagship",
            "controls",
            "extend-scale",
            "extend-large",
            "extend-xl",
        ],
        nargs="+",
    )
    for group in p.parse_args().phase:
        if group == "extend-scale":
            for size in ("nano", "small", "large"):
                fit("scale_" + size, size, "classic", steps=12288, interval=512)
        elif group == "extend-large":
            fit("long_large", "large", "classic", steps=30720, interval=512)
        elif group == "extend-xl":
            fit("xl", "xl", "modern", steps=30720, context=512, interval=512)
        else:
            phase(group)
