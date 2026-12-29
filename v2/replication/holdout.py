"""Create the confirmation sample without changing any historical streams."""

import hashlib
import json
import random
from pathlib import Path

import numpy as np

from prepare import source, split
from src.tokenizer import Tokenizer
from v2.corpus import DIGEST, LIMIT, ROOT, digest, extension, key, screen

DEST = ROOT / "confirmation.bin"
MANIFEST = Path("v2/replication/results/confirmation.json")


def build():
    original = extension()
    path = Path("data/stories.txt")
    if path.stat().st_size < LIMIT:
        path = ROOT / "prefix.txt"
    with path.open("rb") as f:
        raw = f.read(LIMIT)
    assert hashlib.sha256(raw).hexdigest() == DIGEST
    pool = [s.decode().strip() for s in raw[100000000:].split(b"<|endoftext|>")[1:-1]]
    random.Random(2026).shuffle(pool)
    assert pool[:2048] == original
    # The first 2,048 supplied V2.0 candidates. Reserve the following block and screen
    # against the entire previous candidate pool, including previously rejected stories.
    reference = [
        doc for fold in split(source("stories")).values() for doc in fold
    ] + original
    accepted, counts = screen(reference, pool[2048:4096])
    docs = accepted[:1024]
    keys = set(map(key, docs))
    assert len(keys) == 1024 and not keys.intersection(map(key, reference))
    tok = Tokenizer.load("results/bpe.json")
    ids = [i for d in docs for i in tok.encode(d) + [tok.eod]]
    assert ids.count(tok.eod) == 1024
    np.asarray(ids, dtype="<u2").tofile(DEST)
    data = {
        "source_sha256": DIGEST,
        "seed": 2026,
        "candidate_bounds": [2048, 4096],
        "references": len(reference),
        "screen": counts,
        "docs": len(docs),
        "content_ids": len(ids) - len(docs),
        "utf8": sum(len(d.encode()) for d in docs),
        "sha256": digest(DEST),
        "tokenizer_sha256": digest(Path("results/bpe.json")),
    }
    MANIFEST.parent.mkdir(exist_ok=True, parents=True)
    if MANIFEST.exists() and json.loads(MANIFEST.read_text()) != data:
        raise ValueError("Confirmation manifest mismatch")
    MANIFEST.write_text(json.dumps(data, indent=2) + "\n")
    print(data)


if __name__ == "__main__":
    build()
