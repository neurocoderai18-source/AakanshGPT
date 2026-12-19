"""Pre-norm decoder. B batch, T time, D width, H heads, K head width."""

import math
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

SIZES = {
    "nano": (3, 128, 4),
    "small": (5, 256, 4),
    "base": (6, 384, 6),
    "large": (9, 512, 8),
}


@dataclass
class Config:
    layers: int
    width: int
    heads: int
    context: int = 256
    vocab: int = 4096
    dropout: float = 0.1

    def count(self):
        d = self.width
        return (
            (self.vocab + self.context) * d
            + self.layers * (12 * d * d + 13 * d)
            + 2 * d
        )


def cross_entropy(logits, targets):
    # log(sum(exp(z))) - z_target, averaged over all positions.
    z = logits.float()
    return (z.logsumexp(-1) - z.gather(-1, targets.unsqueeze(-1)).squeeze(-1)).mean()


class Norm(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))
        self.bias = nn.Parameter(torch.zeros(d))

    def forward(self, x, fast=False):
        if fast:
            return F.layer_norm(x, (x.size(-1),), self.weight, self.bias)
        centered = x - x.mean(-1, keepdim=True)
        return (
            self.weight
            * centered
            * torch.rsqrt(centered.square().mean(-1, keepdim=True) + 1e-5)
            + self.bias
        )


class Attention(nn.Module):
    def __init__(self, c):
        super().__init__()
        d = c.width
        assert d % c.heads == 0
        self.h = c.heads
        self.qkv = nn.Linear(d, 3 * d)
        self.out = nn.Linear(d, d)

    def forward(self, x, past=None, fast=False):
        b, t, d = x.shape
        # Independent projections packed into a single matrix multiply.
        q, k, v = [
            z.reshape(b, t, self.h, d // self.h).transpose(1, 2)
            for z in self.qkv(x).chunk(3, -1)
        ]
        if past is not None:
            k = torch.cat((past[0], k), 2)
            v = torch.cat((past[1], v), 2)
        n = k.size(2)
        mask = None
        if not fast or past is not None:
            # Cached prefix moves the diagonal right by n-t.
            mask = torch.ones(t, n, dtype=torch.bool, device=x.device).tril(n - t)
        weights = None
        if fast:
            y = F.scaled_dot_product_attention(
                q, k, v, attn_mask=mask, is_causal=mask is None
            )
        else:
            scores = q @ k.transpose(-2, -1) / math.sqrt(d // self.h)  # B,H,T,N
            weights = scores.masked_fill(~mask, -torch.inf).softmax(-1)
            y = weights @ v
        y = y.transpose(1, 2).reshape(b, t, d)
        return self.out(y), (k, v), weights


class Block(nn.Module):
    def __init__(self, c):
        super().__init__()
        d = c.width
        self.first, self.second = Norm(d), Norm(d)
        self.attn = Attention(c)
        self.expand = nn.Linear(d, 4 * d)
        self.project = nn.Linear(4 * d, d)
        self.drop = nn.Dropout(c.dropout)

    def forward(self, x, past, fast):
        y, state, weights = self.attn(self.first(x, fast), past, fast)
        x = x + self.drop(y)
        hidden = F.gelu(self.expand(self.second(x, fast)))  # B,T,4D
        return x + self.drop(self.project(hidden)), state, weights


class GPT(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.c = c
        self.token = nn.Embedding(c.vocab, c.width)
        self.pos = nn.Embedding(c.context, c.width)
        self.blocks = nn.ModuleList(Block(c) for _ in range(c.layers))
        self.norm = Norm(c.width)
        for m in self.modules():
            if isinstance(m, (nn.Linear, nn.Embedding)):
                nn.init.normal_(m.weight, std=0.02)
                if isinstance(m, nn.Linear):
                    nn.init.zeros_(m.bias)
        assert sum(p.numel() for p in self.parameters()) == c.count()

    def forward(self, ids, cache=None, fast=False, last=False):
        start = 0 if cache is None else cache[0][0].size(2)
        end = start + ids.size(1)
        if end > self.c.context:
            raise ValueError("Rebuild window before exceeding positional table")
        x = self.token(ids) + self.pos(
            torch.arange(start, end, device=ids.device)
        )  # B,T,D
        states, maps = [], []
        for i, block in enumerate(self.blocks):
            x, state, a = block(x, None if cache is None else cache[i], fast)
            states.append(state)
            if a is not None:
                maps.append(a)
        h = self.norm(x[:, -1:] if last else x, fast)
        return F.linear(h, self.token.weight), states, maps  # B,T,V tied output
