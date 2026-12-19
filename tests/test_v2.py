from dataclasses import replace

import pytest
import torch
from torch.nn import functional as F

from src.model import GPT
from src.model import Config as Old
from v2.model import (
    SHAPES,
    VARIANTS,
    Config,
    Decoder,
    RMSNorm,
    Static,
    config,
    expand_kv,
    gated,
    rotate,
    tables,
)

torch.set_num_threads(2)


def tiny(**kw):
    return replace(
        Config(
            2,
            32,
            4,
            2,
            64,
            context=20,
            vocab=97,
            rope=True,
            rms=True,
            swiglu=True,
            bias=False,
        ),
        **kw,
    )


def test_rotation():
    c, s = tables(10, 8, 10000.0)
    x = torch.randn(2, 4, 1, 8)
    y = rotate(x, c, s)
    torch.testing.assert_close(y.norm(dim=-1), x.norm(dim=-1).expand(2, 4, 10))
    torch.testing.assert_close(y[:, :, 0], x[:, :, 0])
    torch.testing.assert_close(
        y[:, :, 1, 0],
        x[:, :, 0, 0] * torch.tensor(1.0).cos()
        - x[:, :, 0, 1] * torch.tensor(1.0).sin(),
    )
    z = rotate(torch.randn_like(x), c, s)
    torch.testing.assert_close(
        (y[:, :, 2] * z[:, :, 5]).sum(-1), (y[:, :, 4] * z[:, :, 7]).sum(-1)
    )
    assert abs(c[2, 1].item() - torch.cos(torch.tensor(0.2)).item()) < 1e-6


def test_rms():
    x = torch.randn(2, 8, 16) + 2
    m = RMSNorm(16)
    torch.testing.assert_close(m(x), F.rms_norm(x, (16,), m.weight, 1e-5))
    assert m(x).mean() > 0.4 and m(torch.zeros_like(x)).isfinite().all()


def test_swiglu():
    x = torch.randn(2, 3, 24)
    a, b = x.chunk(2, -1)
    torch.testing.assert_close(gated(x), a * a.sigmoid() * b)
    assert gated(x).shape == (2, 3, 12)


def test_group_mapping():
    a = torch.arange(2).view(1, 2, 1, 1)
    assert expand_kv(a, 6).flatten().tolist() == [0, 0, 0, 1, 1, 1]
    with pytest.raises(ValueError):
        tiny(kv=3)


@pytest.mark.parametrize("kv", [1, 2, 4])
def test_attention_cache(kv):
    m = Decoder(tiny(kv=kv)).eval()
    x = torch.randint(97, (3, 14))
    z, _, a = m(x, fast=False)
    torch.testing.assert_close(z, m(x)[0])
    assert not a[0].triu(1).any()
    torch.testing.assert_close(a[0].sum(-1), torch.ones(3, 4, 14))
    torch.testing.assert_close(z[:, :8], m(x[:, :8])[0])
    with torch.no_grad():
        for state in (None, Static(14)):
            pieces = []
            for part in (x[:, :7], x[:, 7:13], x[:, 13:]):
                y, state, _ = m(part, state)
                pieces.append(y)
            torch.testing.assert_close(torch.cat(pieces, 1), z, atol=2e-6, rtol=1e-5)
        assert state.buffers[0][0].shape == (3, kv, 14, 8)
        with pytest.raises(ValueError):
            m(x[:, :1], state)


def test_classic_v1():
    v1 = GPT(Old(2, 32, 4, 20, 97)).eval()
    m = Decoder(
        tiny(kv=4, hidden=128, rope=False, rms=False, swiglu=False, bias=True)
    ).eval()
    m.load_state_dict(v1.state_dict())
    x = torch.randint(97, (2, 15))
    torch.testing.assert_close(m(x)[0], v1(x)[0])


def test_counts():
    for size in SHAPES:
        base = config(size, "classic")
        for v in VARIANTS:
            c = config(size, v)
            assert abs(c.count() / base.count() - 1) < 0.02
            with torch.device("meta"):
                assert sum(p.numel() for p in Decoder(c).parameters()) == c.count()


def test_learn():
    torch.manual_seed(2)
    m = Decoder(tiny(dropout=0))
    opt = torch.optim.AdamW(m.parameters(), lr=0.01)
    x = torch.randint(97, (2, 12))
    for step in range(40):
        opt.zero_grad()
        loss = F.cross_entropy(m(x[:, :-1])[0].transpose(1, 2), x[:, 1:])
        loss.backward()
        if step == 0:
            initial = loss.item()
            assert all(p.grad.norm() > 0 for p in m.parameters())
        opt.step()
    assert loss.item() < 0.15 * initial
