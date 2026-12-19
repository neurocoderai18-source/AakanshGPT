import unittest

import torch
from torch.nn import functional as F

from prepare import split
from src.model import GPT, SIZES, Config, Norm, cross_entropy
from src.tokenizer import Tokenizer


class Checks(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        torch.manual_seed(8)
        self.m = GPT(Config(2, 32, 4, 16, 50, 0)).eval()
        self.x = torch.randint(50, (2, 10))

    def test_tokenizers(self):
        for char in [False, True]:
            t = Tokenizer.fit("aa aa aaaa", 258, char)
            if not char:
                self.assertEqual(t.rules, ((97, 97),))
                self.assertEqual(t.encode("aaaa"), [256, 256])
            s = "ñ 星🙂  \n\t café"
            self.assertEqual(t.decode(t.encode(s)), s)

    def test_split(self):
        docs = [str(i) for i in range(100)] + [" 0 "]
        p = split(docs)
        self.assertEqual(list(map(len, p.values())), [90, 5, 5])
        self.assertEqual(len(set.union(*(set(x) for x in p.values()))), 100)
        self.assertEqual(p, split(docs))

    def test_math(self):
        z = torch.randn(3, 7, 32)
        torch.testing.assert_close(Norm(32)(z), F.layer_norm(z, (32,)))
        y = torch.randint(32, (3, 7))
        torch.testing.assert_close(
            cross_entropy(z, y), F.cross_entropy(z.flatten(0, 1), y.flatten())
        )

    def test_causal(self):
        z, kv, maps = self.m(self.x)
        self.assertEqual(z.shape, (2, 10, 50))
        for a in maps:
            self.assertEqual(a.shape, (2, 4, 10, 10))
            self.assertFalse(a.triu(1).any())
            torch.testing.assert_close(a.sum(-1), torch.ones(2, 4, 10))
        torch.testing.assert_close(
            z, self.m(self.x, fast=True)[0], atol=1e-6, rtol=1e-5
        )
        prefix, cache, _ = self.m(self.x[:, :6])
        torch.testing.assert_close(prefix, z[:, :6])
        for fast in (True, False):
            torch.testing.assert_close(
                self.m(self.x[:, 6:], cache, fast)[0], z[:, 6:], atol=1e-6, rtol=1e-5
            )

    def test_gradient(self):
        m = self.m
        z = m(self.x)[0]
        cross_entropy(z, self.x.roll(-1, 1)).backward()
        self.assertTrue(all(p.grad.abs().sum() > 0 for p in m.parameters()))
        self.assertAlmostEqual(m.token.weight.std().item(), 0.02, delta=0.002)
        h = []
        hook = m.norm.register_forward_hook(lambda mod, inputs, out: h.append(out))
        z = m(self.x)[0]
        hook.remove()
        torch.testing.assert_close(z, h[0] @ m.token.weight.T)

    def test_counts(self):
        for size in SIZES.values():
            c = Config(*size)
            self.assertEqual(c.count(), sum(p.numel() for p in GPT(c).parameters()))

    def test_overfit(self):
        opt = torch.optim.AdamW(self.m.parameters(), lr=0.01)
        losses = []
        for _ in range(40):
            loss = cross_entropy(self.m(self.x)[0], self.x.roll(-1, 1))
            opt.zero_grad()
            loss.backward()
            opt.step()
            losses.append(loss.item())
        print("fixed batch", losses[0], losses[-1])
        self.assertLess(losses[-1], 0.1 * losses[0])
