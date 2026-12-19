"""Switchable pre-norm decoder. Shapes use B batch, T time, D width, H queries, G KV heads, K=D/H."""

import math
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from src.model import SIZES, Norm

SHAPES = {**SIZES, "xl": (12, 576, 9)}
VARIANTS = {
    "classic": "",
    "rope": "r",
    "rms": "n",
    "swiglu": "s",
    "gqa": "g",
    "rope_rms": "rn",
    "trio": "rns",
    "modern": "rnsgb",
}


@dataclass
class Config:
    layers: int
    width: int
    heads: int
    kv: int
    hidden: int
    context: int = 256
    vocab: int = 4096
    dropout: float = 0.1
    rope: bool = False
    rms: bool = False
    swiglu: bool = False
    bias: bool = True
    theta: float = 10000.0
    native_gqa: bool = False

    def __post_init__(self):
        if (
            self.kv < 1
            or self.heads % self.kv
            or self.width % self.heads
            or (self.rope and self.dim % 2)
        ):
            raise ValueError("Invalid query/KV/rotation geometry")

    @property
    def dim(self):
        return self.width // self.heads

    def count(self):
        d, f = self.width, self.hidden
        qkv = d + 2 * self.kv * self.dim
        up = f * (1 + self.swiglu)
        norm = d * (2 - int(self.rms))
        block = (d + self.bias) * (qkv + d + up) + (f + self.bias) * d + 2 * norm
        return (
            d * (self.vocab + (0 if self.rope else self.context))
            + self.layers * block
            + norm
        )


def config(size="base", variant="modern", context=None):
    l, d, h = SHAPES[size]
    t = context or (512 if size == "xl" else 256)
    v = VARIANTS[variant]
    ref = Config(l, d, h, h, 4 * d, t)
    c = Config(
        l,
        d,
        h,
        3 if h in (6, 9) else h // 2,
        4 * d,
        t,
        rope="r" in v,
        rms="n" in v,
        swiglu="s" in v,
        bias="b" not in v,
    )
    if "g" not in v:
        c.kv = h
    # Closest multiple of 8 to the Classic budget. Compensate for positions and shared KV.
    target = ref.count()
    c.hidden = min(
        range(d, 6 * d + 1, 8),
        key=lambda f: abs(Config(**(vars(c) | {"hidden": f})).count() - target),
    )
    return c


def tables(t, k, theta):
    inv = theta ** (-torch.arange(0, k, 2, dtype=torch.float32) / k)
    phase = torch.outer(torch.arange(t, dtype=torch.float32), inv)
    return phase.cos(), phase.sin()


def rotate(x, cos, sin):
    # [B,H,T,K/2] even/odd coordinates, broadcast [T,K/2] over batch and heads.
    a, b = x[..., ::2], x[..., 1::2]
    return torch.stack((a * cos - b * sin, a * sin + b * cos), -1).flatten(-2)


class RMSNorm(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))

    def forward(self, x, fast=False):
        z = x.float()
        return (z * torch.rsqrt(z.square().mean(-1, keepdim=True) + 1e-5)).to(
            x.dtype
        ) * self.weight


class Static:
    """Preallocate on first use in the projection dtype. One cache per request."""

    def __init__(self, capacity):
        self.capacity = capacity
        self.buffers = {}
        self.length = 0

    def append(self, layer, k, v):
        end = self.length + k.size(2)
        if end > self.capacity:
            raise ValueError("Cache capacity exceeded")
        if layer not in self.buffers:
            shape = (*k.shape[:2], self.capacity, k.size(-1))
            self.buffers[layer] = (k.new_empty(shape), v.new_empty(shape))
        a, b = self.buffers[layer]
        if a.shape[:2] != k.shape[:2]:
            raise ValueError("Cache batch or heads changed")
        a[:, :, self.length : end].copy_(k)
        b[:, :, self.length : end].copy_(v)
        return a[:, :, :end], b[:, :, :end]


def expand_kv(x, h):
    return x if h == x.size(1) else x.repeat_interleave(h // x.size(1), dim=1)


class Attention(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.c = c
        d = c.width
        self.qkv = nn.Linear(d, d + 2 * c.kv * c.dim, bias=c.bias)
        self.out = nn.Linear(d, d, bias=c.bias)

    def forward(self, x, trig, past, index, fast, legacy=False):
        b, t, d = x.shape
        h, g, k = self.c.heads, self.c.kv, self.c.dim
        q, key, v = self.qkv(x).split((d, g * k, g * k), -1)
        q, key, v = [a.view(b, t, -1, k).transpose(1, 2) for a in (q, key, v)]
        if trig is not None:
            q, key = rotate(q, *trig), rotate(key, *trig)
        if isinstance(past, Static):
            key, v = past.append(index, key, v)
        elif past is not None:
            key, v = [
                torch.cat((old, new), 2) for old, new in zip(past[index], (key, v))
            ]
        # The stored tensors have G heads even when the computation uses H.
        state = (key, v)
        n = key.size(2)
        mask = None
        if not fast or (past is not None and (t > 1 or legacy)):
            mask = torch.ones(t, n, device=x.device, dtype=torch.bool).tril(n - t)
        weights = None
        if fast:
            # No forbidden keys for one new query. A top-left causal mask would be wrong.
            if self.c.native_gqa and g != h:
                y = F.scaled_dot_product_attention(
                    q, key, v, attn_mask=mask, is_causal=past is None, enable_gqa=True
                )
            else:
                y = F.scaled_dot_product_attention(
                    q,
                    expand_kv(key, h),
                    expand_kv(v, h),
                    attn_mask=mask,
                    is_causal=past is None,
                )
        else:
            scores = q @ expand_kv(key, h).transpose(-2, -1) / math.sqrt(k)
            weights = scores.masked_fill(~mask, -torch.inf).softmax(-1)
            y = weights @ expand_kv(v, h)
        return self.out(y.transpose(1, 2).reshape(b, t, d)), state, weights


def gated(x):
    gate, value = x.chunk(2, -1)
    return F.silu(gate) * value


class Block(nn.Module):
    def __init__(self, c):
        super().__init__()
        d = c.width
        norm = RMSNorm if c.rms else Norm
        self.first, self.second = norm(d), norm(d)
        self.attn = Attention(c)
        self.expand = nn.Linear(d, c.hidden * (1 + c.swiglu), bias=c.bias)
        self.project = nn.Linear(c.hidden, d, bias=c.bias)
        self.drop = nn.Dropout(c.dropout)
        self.act = gated if c.swiglu else F.gelu

    def forward(self, x, trig, past, index, fast, legacy):
        y, kv, w = self.attn(self.first(x, fast), trig, past, index, fast, legacy)
        x = x + self.drop(y)
        ff = self.act(self.expand(self.second(x, fast)))  # B,T,F
        return x + self.drop(self.project(ff)), kv, w


class Decoder(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.c = c
        self.token = nn.Embedding(c.vocab, c.width)
        if c.rope:
            cos, sin = tables(c.context, c.dim, c.theta)
            self.register_buffer("cos", cos, persistent=False)
            self.register_buffer("sin", sin, persistent=False)
        else:
            self.pos = nn.Embedding(c.context, c.width)
        self.blocks = nn.ModuleList(Block(c) for _ in range(c.layers))
        self.norm = (RMSNorm if c.rms else Norm)(c.width)
        for module in self.modules():
            if isinstance(module, (nn.Linear, nn.Embedding)):
                nn.init.normal_(module.weight, std=0.02)
                if isinstance(module, nn.Linear) and module.bias is not None:
                    nn.init.zeros_(module.bias)
        assert sum(p.numel() for p in self.parameters()) == c.count()

    def forward(self, ids, cache=None, fast=True, last=False, legacy=False):
        static = isinstance(cache, Static)
        start = (
            cache.length if static else (0 if cache is None else cache[0][0].size(2))
        )
        end = start + ids.size(1)
        if end > self.c.context:
            raise ValueError("Rebuild cropped prefix")
        x = self.token(ids)
        trig = None
        if self.c.rope:
            dtype = (
                torch.get_autocast_dtype(x.device.type)
                if torch.is_autocast_enabled(x.device.type)
                else x.dtype
            )
            trig = (self.cos[start:end].to(dtype), self.sin[start:end].to(dtype))
        else:
            x = x + self.pos.weight[start:end]
        states, maps = [], []
        for i, block in enumerate(self.blocks):
            x, kv, w = block(x, trig, cache, i, fast, legacy)
            if not static:
                states.append(kv)
            if w is not None:
                maps.append(w)
        if static:
            cache.length = end
        h = self.norm(x[:, -1:] if last else x, fast)
        return F.linear(h, self.token.weight), cache if static else states, maps
