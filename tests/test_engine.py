import json
import tempfile
from contextlib import chdir
from pathlib import Path

import numpy as np
import torch

from src.generation import distribution, load, stream
from src.model import GPT, Config
from src.quantization import pack, unpack
from src.tokenizer import Tokenizer
from train import train


def test_sampling():
    x = torch.tensor([1.0, 10.0, 9.0, -3.0])
    assert distribution(x, [], 0).tolist() == [0, 1, 0, 0]
    assert distribution(x, [], 1, 2, 1).count_nonzero() == 2
    assert distribution(x, [], 1, 0, 0.6).count_nonzero() == 1
    assert distribution(x, [1], 0, penalty=2).argmax() == 2
    assert distribution(x, [], 1, 0, 1).sum().allclose(torch.tensor(1.0))


def test_stream_and_rolling_cache():
    t = Tokenizer()
    torch.manual_seed(33)
    m = GPT(Config(1, 16, 2, 6, t.size)).eval()

    def run(cache):
        return list(stream(m, t, "abc", 20, cached=cache, seed=3))

    assert len(run(True)) > 6
    assert run(True) == run(False) == run(True)


def test_quant():
    for bits in (4, 8, 16, 32):
        w = torch.randn(9, 7)
        w[0] = 0
        p = pack({"a": w}, bits)
        restored = unpack(p)["a"]
        tol = (
            w.abs().max() / ((1 << bits) - 2) + 1e-6
            if bits < 16
            else 0.002
            if bits == 16
            else 0
        )
        assert (w - restored).abs().max() <= tol
        if bits == 4:
            assert p["a"][0].numel() == 32


def test_restore():
    with tempfile.TemporaryDirectory() as tmp, chdir(tmp):
        Path("data").mkdir()
        t = Tokenizer.fit("aabb " * 20)
        t.save("data/bpe.json")
        assert Tokenizer.load("data/bpe.json").rules == t.rules
        for split in ("train", "valid"):
            np.arange(33000, dtype=np.uint16).__mod__(256).tofile(
                f"data/bpe.{split}.bin"
            )
        args = dict(steps=4, batch=64, context=16, interval=2, device="cpu")
        train(**args, name="full")
        train(**args, name="resume", stop=2)
        train(**args, name="resume", resume=True)
        for key in ("model", "rng"):
            a, b = [
                torch.load(f"checkpoints/{n}.pt", weights_only=True)[key]
                for n in ["full", "resume"]
            ]
            torch.testing.assert_close(a, b, rtol=0, atol=0)
        assert load("resume").c.context == 16
        assert len(json.loads(Path("results/resume.json").read_text())["history"]) == 2
