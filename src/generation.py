import codecs

import torch

from .model import GPT, Config


def load(name="base", device="cpu"):
    state = torch.load(
        f"checkpoints/{name}.best.pt", map_location="cpu", weights_only=True
    )
    model = GPT(Config(**state["config"]))
    model.load_state_dict(state["model"])
    return model.to(device).eval()


def distribution(logits, history, temperature=0.8, k=40, p=0.95, penalty=1.0):
    z = logits.float().clone()
    if penalty != 1:
        ids = list(set(history))
        z[ids] = torch.where(z[ids] > 0, z[ids] / penalty, z[ids] * penalty)
    if temperature == 0:
        return torch.zeros_like(z).scatter_(0, z.argmax().view(1), 1.0)
    z /= temperature
    values, order = z.sort(descending=True)
    if k:
        values[k:] = -torch.inf
    probs = values.softmax(0)
    probs[probs.cumsum(0) - probs >= p] = 0
    return torch.zeros_like(probs).scatter_(0, order, probs / probs.sum())


def stream(model, tok, prompt, limit=80, seed=42, cached=True, **settings):
    device = model.token.weight.device
    rng = torch.Generator(device=device).manual_seed(seed)
    ids = tok.encode(prompt) or [tok.eod]
    decoder = codecs.getincrementaldecoder("utf8")(errors="replace")
    cache = None
    for _ in range(limit):
        window = ids[-model.c.context :]
        # Recompute all retained states after the learned positions shift.
        if not cached or len(ids) > model.c.context:
            cache = None
        with torch.inference_mode():
            x = torch.tensor([window if cache is None else ids[-1:]], device=device)
            logits, cache, _ = model(x, cache, fast=True, last=True)
            probs = distribution(logits[0, 0], window, **settings)
            nxt = torch.multinomial(probs, 1, generator=rng).item()
        if nxt == tok.eod:
            break
        ids.append(nxt)
        yield decoder.decode(tok.table[nxt])
    tail = decoder.decode(b"", final=True)
    if tail:
        yield tail
