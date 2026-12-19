"""Download pinned inputs and build memory-mappable uint16 streams."""

import hashlib
import json
import random
import urllib.request
from array import array
from pathlib import Path

from src.tokenizer import Tokenizer

ROOT = Path("data")
SOURCES = {
    "stories": (
        "https://huggingface.co/datasets/roneneldan/TinyStories/resolve/f54c09fd23315a6f9c86f9dc80f725de7d8f9c64/TinyStories-train.txt",
        100_000_000,
        "81eb6e16a0475644a04d5ed59e678cccc8469567e08ab6c2dec7bd3ef52d30b4",
    ),
    "shakespeare": (
        "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt",
        1115394,
        "86c4e6aa9db7c042ec79f339dcb96d42b0075e16b8fc2e86bf0ca57e2dc565ed",
    ),
}


def source(name):
    url, n, digest = SOURCES[name]
    path = ROOT / (name + ".txt")
    if not path.exists() or path.stat().st_size < n:
        req = urllib.request.Request(url, headers={"Range": f"bytes=0-{n - 1}"})
        with urllib.request.urlopen(req, timeout=180) as connection:
            raw = connection.read(n)
        if hashlib.sha256(raw).hexdigest() != digest:
            raise ValueError("Unexpected download")
        path.write_bytes(raw)
    with path.open("rb") as f:
        raw = f.read(n)
    if hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError(f"Check cached {name}")
    if name == "stories":
        return raw.rsplit(b"<|endoftext|>", 1)[0].decode().split("<|endoftext|>")
    return raw.decode().split("\n\n")


def split(docs):
    unique = {}
    for d in docs:
        if d.strip():
            unique.setdefault(" ".join(d.casefold().split()), d.strip())
    pool = list(unique.values())
    random.Random(42).shuffle(pool)
    n = len(pool) // 20
    return dict(train=pool[2 * n :], valid=pool[:n], test=pool[n : 2 * n])


def prepare(name):
    docs = source(name)
    parts = split(docs)
    report = dict(
        source=SOURCES[name], removed=len(docs) - sum(map(len, parts.values()))
    )
    for char in [True, False] if name == "stories" else [True]:
        tag = ("char" if char else "bpe") if name == "stories" else name
        sample = "\n".join(parts["train"][:8000])
        tok = Tokenizer.fit(sample, character=char)
        print(tag, tok.size, flush=True)
        if not char:
            assert tok.size == 4096
        tok.save(ROOT / f"{tag}.json")
        report[tag] = {"vocab": tok.size}
        for key, group in parts.items():
            path = ROOT / f"{tag}.{key}.bin"
            used = set()
            with path.open("wb") as out:
                for doc in group:
                    ids = tok.encode(doc) + [tok.eod]
                    used.update(ids)
                    array("H", ids).tofile(out)
            report[tag][key] = dict(
                docs=len(group),
                chars=sum(map(len, group)),
                words=sum(len(d.split()) for d in group),
                tokens=path.stat().st_size // 2,
                bytes=path.stat().st_size,
                types=len(used),
                sha256=hashlib.file_digest(path.open("rb"), "sha256").hexdigest(),
            )
    manifest = "shakespeare_dataset" if name == "shakespeare" else name
    Path(f"results/{manifest}.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    ROOT.mkdir(exist_ok=True)
    Path("results").mkdir(exist_ok=True)
    for corpus in reversed(SOURCES):
        prepare(corpus)
