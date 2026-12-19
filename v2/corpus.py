"""Audit V1 streams. Screen evaluation documents with bottom-k word shingles."""

import hashlib
import json
import random
import re
import urllib.request
import zlib
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from prepare import SOURCES, source, split
from src.tokenizer import Tokenizer

ROOT = Path("data/v2")
OUT = Path("v2/results")
LIMIT = 153600000
DIGEST = "fb1a135bf33ed5e2641aa7581316f81aa8393015316cbd9c805646ea2260eb62"


def digest(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def key(doc):
    return " ".join(doc.casefold().split())


def shingles(doc, n=5):
    words = re.findall(r"\w+", doc.casefold())
    return {
        zlib.crc32(" ".join(words[i : i + n]).encode())
        for i in range(len(words) - n + 1)
    }


def similar(a, b):
    return bool(a and b) and len(a & b) >= 0.8 * len(a | b)


def screen(reference, candidates):
    """Reject normalized matches and probable near copies. Misses are possible."""
    keys = {key(x) for x in reference}
    accepted = []
    counts = Counter()
    lookup = defaultdict(list)
    sets = []
    for doc in candidates:
        k = key(doc)
        if not k or k in keys:
            counts["exact"] += 1
            continue
        keys.add(k)
        s = shingles(doc)
        if len(s) < 8:
            counts["too_short"] += 1
            continue
        anchors = sorted(s)[:8]
        if any(similar(s, sets[i]) for h in anchors for i in lookup[h]):
            counts["near_within"] += 1
            continue
        for h in anchors:
            lookup[h].append(len(sets))
        sets.append(s)
        accepted.append(doc)
    reject = set()
    for doc in reference:
        s = shingles(doc)
        for h in sorted(s)[:8]:
            for i in lookup.get(h, ()):
                if i not in reject and similar(s, sets[i]):
                    reject.add(i)
    counts["near_reference"] = len(reject)
    return [d for i, d in enumerate(accepted) if i not in reject], dict(counts)


def extension():
    path = Path("data/stories.txt")
    if path.stat().st_size < LIMIT:
        path = ROOT / "prefix.txt"
        if not path.exists():
            req = urllib.request.Request(
                SOURCES["stories"][0], headers={"Range": f"bytes=0-{LIMIT - 1}"}
            )
            with urllib.request.urlopen(req, timeout=240) as f:
                raw = f.read(LIMIT)
            if hashlib.sha256(raw).hexdigest() != DIGEST:
                raise ValueError("Wrong TinyStories prefix")
            path.write_bytes(raw)
    with path.open("rb") as f:
        raw = f.read(LIMIT)
    assert hashlib.sha256(raw).hexdigest() == DIGEST
    # Drop fragments on both sides of the new byte range.
    docs = [d.decode().strip() for d in raw[100000000:].split(b"<|endoftext|>")[1:-1]]
    random.Random(2026).shuffle(docs)
    return docs[:2048]


def build():
    ROOT.mkdir(exist_ok=True, parents=True)
    OUT.mkdir(exist_ok=True)
    parts = split(source("stories"))
    tok = Tokenizer.load("results/bpe.json")
    assert Tokenizer.fit("\n".join(parts["train"][:8000])).rules == tok.rules
    manifest = json.loads(Path("results/stories.json").read_text())
    report = {
        "prefix_sha256": DIGEST,
        "seed": 2026,
        "source": SOURCES["stories"][0],
        "merges": len(tok.rules),
    }
    for name, docs in parts.items():
        path = Path(f"data/bpe.{name}.bin")
        a = np.memmap(path, dtype="<u2", mode="r")
        assert digest(path) == manifest["bpe"][name]["sha256"]
        assert (a == tok.eod).sum() == len(docs)
        assert all(tok.decode(tok.encode(d)) == d for d in docs[:32])
        report[name] = dict(
            docs=len(docs),
            sha256=digest(path),
            positions=len(a),
            types=len(np.unique(a)),
        )
        if name != "train":
            rows = a[1:131073].reshape(-1, 256)
            report[name]["repeated_windows"] = len(rows) - len(np.unique(rows, axis=0))
    valid, report["valid_screen"] = screen(parts["train"], parts["valid"])
    old, report["test_screen"] = screen(parts["train"] + parts["valid"], parts["test"])
    fresh, report["fresh_screen"] = screen(sum(parts.values(), []), extension())
    assert len(fresh) >= 1024
    for name, group in [
        ("dev", valid[:512]),
        ("legacy_screened", old[:512]),
        ("final", fresh[:1024]),
    ]:
        path = ROOT / f"{name}.bin"
        ids = [i for d in group for i in tok.encode(d) + [tok.eod]]
        np.asarray(ids, dtype="<u2").tofile(path)
        report[name] = dict(
            docs=len(group),
            positions=len(ids),
            sha256=digest(path),
            utf8=sum(len(d.encode()) for d in group),
        )
    (OUT / "corpus.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    build()
