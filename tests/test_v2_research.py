from contextlib import chdir
from pathlib import Path

import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient
from torch.nn import functional as F

from src.tokenizer import Tokenizer
from v2 import api
from v2.cache import cache_bytes, crossovers
from v2.context import make_queries, retrieval_data
from v2.corpus import screen
from v2.metrics import batches, bootstrap, score
from v2.model import Config, Decoder, Static, config
from v2.overlap import analyze
from v2.quant import decode, encode, pack, reconstruct
from v2.samples import diversity, prompts
from v2.train import fit, objective, paired_order


def test_tokenizer_artifact():
    t = Tokenizer.load("results/bpe.json")
    assert len(t.rules) == 3839 and t.eod == 4095
    for s in ("one  two", "नमस्ते 🌳💧", "a\t\r\nb", "<|endoftext|>"):
        assert t.decode(t.encode(s)) == s and t.eod not in t.encode(s)


def test_screen_exact_and_near():
    original = " ".join(str(i) for i in range(90))
    other = " ".join(str(i) for i in range(101, 180))
    kept, counts = screen(
        [original], [original + " ", original.replace("42", "99"), other, other]
    )
    assert kept == [other] and counts["near_reference"] == 1 and counts["exact"] == 2


def test_distillation():
    y = torch.tensor([[1, 2]])
    s = torch.tensor([[[1.0, 2.0, -1.0], [0.0, 1.0, 0.1]]], requires_grad=True)
    t = torch.tensor([[[0.0, 2.0, 4.0], [1.0, 0.0, 0.1]]], requires_grad=True)
    combined, ce = objective(s, y, t, temp=3, alpha=0.3)
    q = (t / 3).softmax(-1)
    kl = (q * (q.log() - (s / 3).log_softmax(-1))).sum(-1).mean()
    torch.testing.assert_close(combined, 0.7 * ce + 2.7 * kl)
    combined.backward()
    assert t.grad is None and s.grad.norm() > 0
    torch.testing.assert_close(
        objective(s, y, s, alpha=1)[0], torch.tensor(0.0), atol=1e-6, rtol=0
    )


def test_paired_order():
    a = paired_order(42, 640, 8192, 256, 250000)
    torch.rand(3000)
    b = paired_order(42, 1280, 8192, 256, 250000)
    assert torch.equal(a, b[:640])
    assert not torch.equal(a, paired_order(71, 640, 8192, 256, 250000))


def test_resume(tmp_path):
    tok = Path("results/bpe.json").read_bytes()
    with chdir(tmp_path):
        Path("results").mkdir()
        Path("results/bpe.json").write_bytes(tok)
        ids = torch.arange(33000) % 4000
        args = dict(
            steps=4,
            interval=2,
            context=16,
            variant="modern",
            streams=(ids, ids),
            device="cpu",
            batch=32,
        )
        fit("one", **args)
        fit("two", stop=2, **args)
        fit("two", **args)
        left, right = [
            torch.load(
                f"checkpoints/v2/{key}.resume.pt", weights_only=True, map_location="cpu"
            )
            for key in ("one", "two")
        ]
        for k in ("rng", "model", "optimizer"):
            torch.testing.assert_close(left[k], right[k], rtol=0, atol=0)
        with pytest.raises(ValueError):
            fit("two", **args, seed=71)


@pytest.mark.parametrize("kind", ["tensor", "row", "group"])
@pytest.mark.parametrize("bits", [4, 8])
def test_quantizer(kind, bits):
    w = torch.randn(7, 13)
    w[0] = 0
    obj = encode(w, bits, kind)
    actual = decode(obj)
    assert actual.shape == w.shape
    bound = (
        obj["scale"]
        .repeat_interleave(obj["length"])
        .flatten()[: w.numel()]
        .reshape_as(w)
        / 2
    )
    assert ((w - actual).abs() <= bound + 1e-6).all()
    assert (
        obj["codes"].numel() == (obj["scale"].numel() * obj["length"] * bits + 7) // 8
    )


def test_mixed():
    c = config("nano")
    m = Decoder(c)
    packed = pack(
        m.state_dict(),
        {
            "shared": "fp16",
            "attention": "8_group",
            "feedforward": "4_group",
            "other": "fp32",
        },
    )
    assert packed["token.weight"].dtype == torch.float16
    restored = reconstruct(c, packed)
    assert restored(torch.tensor([[1, 2]]))[0].isfinite().all()


def test_document_metrics():
    docs = [torch.tensor([4, 8, 3, 9]), torch.tensor([5, 2, 8])]
    target = []
    for _, x, y in batches(docs, 3, eod=9):
        target += y[y != -1].tolist()
    assert sorted(target) == [2, 3, 4, 5, 8, 8, 9]
    m = Decoder(config("nano", context=4)).eval()
    metrics, stats, pred = score(m, docs, 14)
    with torch.no_grad():
        truth = sum(
            float(
                F.cross_entropy(
                    m(torch.tensor([[4095] + d[:-1].tolist()]))[0][0],
                    d,
                    reduction="sum",
                )
            )
            for d in docs
        )
    assert metrics["loss"] == pytest.approx(truth / 7)
    assert metrics["bpb"] == pytest.approx(truth / 14 / np.log(2))
    assert stats[:, 1].tolist() == [4, 3] and len(pred) == 7
    assert metrics["top5"] >= metrics["top1"]


def test_paired_bootstrap():
    a = np.array([[3.0, 1.0], [12.0, 6.0], [8.0, 4.0]])
    b = a.copy()
    b[:, 0] -= 0.5 * a[:, 1]
    r = bootstrap(a, b, trials=250)
    assert r["ci95"] == [-0.5, -0.5] and r["loss_delta"] == -0.5
    with pytest.raises(ValueError):
        bootstrap(a, b[::-1])


def test_repetition_and_overlap():
    assert diversity("a b a b a")["repetition"] == pytest.approx(1 / 3)
    item = dict(
        index=0,
        category="dialogue",
        prompt="He said ",
        text="one two three four five six seven eight nine",
    )
    out = analyze([item], ["He said " + item["text"] + "."])[0]
    assert (
        out["prompt_plus_completion"]
        and out["substring"]
        and out["matched8"] == 1
        and out["longest_at_least_3"] == 8
    )
    assert not analyze([item], ["one two three four", "five six seven eight nine"])[0][
        "substring"
    ]


def test_suite():
    assert len(set(p for _, p in prompts())) >= 50
    colors, trials = retrieval_data(api.tok)
    x, y = make_queries(trials, 128, [42] * 50000)
    assert x.shape == (256, 128) and y.bincount().tolist() == [64] * 4
    assert len(set(colors)) == 4


def test_cache_accounting():
    m = Decoder(Config(2, 32, 4, 1, 64, 20, 90)).eval()
    cache = Static(20)
    with torch.no_grad():
        m(torch.ones(3, 6, dtype=torch.long), cache)
        assert cache_bytes(cache) == 2 * 2 * 3 * 20 * 8 * 4
        with pytest.raises(ValueError):
            m(torch.ones(1, 1, dtype=torch.long), cache)
    rows = [
        dict(model="m", batch=1, length=n, mode=mode, tokens_s=v)
        for n, mode, v in [
            (32, "full", 50),
            (32, "static", 40),
            (128, "full", 40),
            (128, "static", 45),
        ]
    ]
    assert crossovers(rows)[0]["first_win"] == 128


def test_api_v2(monkeypatch):
    tiny = Decoder(Config(1, 16, 2, 1, 32, context=64, rope=True)).eval()
    monkeypatch.setattr(api, "installed", lambda name: tiny)
    client = TestClient(api.app)
    req = {"text": "Once", "limit": 8, "seed": 5}
    a = client.post("/v2/generate", json=req).json()
    assert a["base_classic"] == a["base_modern"]
    assert a == client.post("/v2/generate", json=req).json()
    assert (
        client.post("/v2/generate", json=req | {"model": "unknown"}).status_code == 422
    )
    assert client.post("/v2/generate", json=req | {"limit": 400}).status_code == 422
    assert client.get("/health").status_code == 200
