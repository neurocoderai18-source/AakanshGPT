"""Local-only service. Start with python -m uvicorn api.main:app."""

import os
from functools import lru_cache
from pathlib import Path

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field

from src.generation import load, stream
from src.tokenizer import Tokenizer

app = FastAPI(title="AakanshGPT", version="1.0")
name = os.getenv("AAKANSH_MODEL", "base")


@lru_cache
def resources():
    if (
        not Path(f"checkpoints/{name}.best.pt").exists()
        or not Path("data/bpe.json").exists()
    ):
        raise HTTPException(503, "Install matching BPE checkpoint and tokenizer")
    model = load(name)
    tok = Tokenizer.load("data/bpe.json")
    if tok.size != model.c.vocab:
        raise HTTPException(503, "Expected a BPE checkpoint")
    return model, tok


class Input(BaseModel):
    model_config = ConfigDict(extra="forbid")
    text: str = Field(min_length=1, max_length=1024)


class Request(Input):
    limit: int = Field(default=64, ge=1, le=256)
    seed: int = Field(default=42, ge=0, le=2**32 - 1)
    temperature: float = Field(default=0.8, ge=0, le=2)
    k: int = Field(default=40, ge=0, le=4096)
    p: float = Field(default=0.95, gt=0, le=1)
    penalty: float = Field(default=1, ge=1, le=2)
    cached: bool = True


class Tokens(BaseModel):
    ids: list[int] = Field(max_length=4096)


@app.get("/health")
def health():
    return {
        "status": "ok",
        "model": name,
        "ready": Path(f"checkpoints/{name}.best.pt").exists()
        and Path("data/bpe.json").exists(),
    }


@app.get("/model-info")
def info():
    model, tok = resources()
    return {
        "name": name,
        "parameters": model.c.count(),
        "config": vars(model.c),
        "eod": tok.eod,
    }


@app.post("/tokenize")
def tokenize(req: Input):
    return {"ids": resources()[1].encode(req.text)}


@app.post("/decode")
def decode(req: Tokens):
    tok = resources()[1]
    if any(i < 0 or i >= tok.size for i in req.ids):
        raise HTTPException(422, "Invalid token ID")
    return {"text": tok.decode(req.ids)}


@app.post("/generate")
def generate(req: Request):
    model, tok = resources()
    return {
        "continuation": "".join(
            stream(model, tok, req.text, **req.model_dump(exclude={"text"}))
        )
    }
