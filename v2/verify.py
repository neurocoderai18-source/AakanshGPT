"""Verify and install released weights, or rescore the installed Base pair locally."""

import argparse
import hashlib
import json
import shutil
from pathlib import Path

ROOT = Path("v2")
MODELS = ["base_classic", "base_modern"]
DEST = Path("checkpoints/v2")


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def install(source):
    files = {
        name: sha
        for sha, name in (
            row.split() for row in (ROOT / "SHA256SUMS").read_text().splitlines()
        )
    }
    for name, sha in files.items():
        if Path(name).name != name or digest(source / name) != sha:
            raise ValueError(f"File mismatch for {name}")
    if digest(Path("results/bpe.json")) != files["bpe.json"]:
        raise ValueError("Checkout tokenizer differs from the release")
    DEST.mkdir(parents=True, exist_ok=True)
    for key in MODELS:
        name = key + ".pt"
        dest = DEST / name
        if dest.exists():
            if digest(dest) != files[name]:
                raise FileExistsError(
                    f"Preserving existing {dest}. Use another checkout."
                )
            continue
        with (source / name).open("rb") as src, dest.open("xb") as out:
            shutil.copyfileobj(src, out)
        assert digest(dest) == files[name]
    print("Verified all payloads and installed the Base pair")


def rescore():
    import torch

    from .metrics import documents, score
    from .train import load, read

    torch.set_num_threads(4)
    docs = documents("final")
    for name in MODELS:
        model = load(name)
        result = score(model, docs, read("corpus")["final"]["utf8"])[0]
        print(name, json.dumps(result))
        if abs(result["loss"] - read("quality")[name]["loss"]) > 1e-4:
            raise ValueError(
                "Unexpected loss. Check weights, device settings and manifest."
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--install", type=Path)
    parser.add_argument("--rescore", action="store_true")
    args = parser.parse_args()
    if args.install:
        install(args.install)
    if args.rescore:
        rescore()
    if not args.install and not args.rescore:
        parser.print_help()
