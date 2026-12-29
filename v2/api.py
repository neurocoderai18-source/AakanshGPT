"""V2 routes alongside the V1 API. Bind the research server to loopback only."""

from functools import lru_cache
from typing import Literal

import torch
from fastapi import HTTPException

from api.main import Request, app
from src.generation import distribution, stream
from src.tokenizer import Tokenizer

from .train import CK, load, read

NAMES = ("base_classic", "base_modern")
tok = Tokenizer.load("results/bpe.json")


class Compare(Request):
    model: Literal["base_classic", "base_modern", "both"] = "both"


@lru_cache(maxsize=2)
def get_model(name, stamp):
    return load(name, "cpu")


def installed(name):
    path = CK / f"{name}.pt"
    if not path.exists():
        raise HTTPException(503, f"Install {name}.pt from the V2 release")
    return get_model(name, path.stat().st_mtime_ns)


@app.get("/v2/models")
def models():
    items = {}
    for name in NAMES:
        record = read(name)
        items[name] = {k: record[k] for k in ("config", "params", "best", "seed")}
        items[name]["installed"] = (CK / f"{name}.pt").exists()
    return items


@app.post("/v2/generate")
def compare(request: Compare):
    names = NAMES if request.model == "both" else [request.model]
    settings = request.model_dump(exclude={"text", "model"})
    output = {}
    for name in names:
        m = installed(name)
        ids = tok.encode(request.text)[-m.c.context :]
        with torch.inference_mode():
            logits = m(torch.tensor([ids]), last=True)[0][0, -1]
            probs = distribution(
                logits, ids, request.temperature, request.k, request.p, request.penalty
            )
            values, indices = probs.topk(8)
        output[name] = dict(
            continuation="".join(stream(m, tok, request.text, **settings)),
            first=[
                dict(id=i, token=tok.decode([i]), p=p)
                for i, p in zip(indices.tolist(), values.tolist())
            ],
        )
    return output
