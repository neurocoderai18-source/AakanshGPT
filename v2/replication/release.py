"""Build or verify the V2.1 payload. Can also generate from a single downloaded file."""

import argparse
import json
import shutil
from pathlib import Path

from v2.verify import digest

from .analysis import NAMES, ROOT, history, read

TOKENIZER = Path("results/bpe.json")
EXTRAS = {"bpe.json", "config.json", "MODEL_CARD.md", "report.pdf"}
FILES = {n + ".pt" for n in NAMES} | EXTRAS


def check(source, names=FILES):
    manifest = {
        name: sha
        for sha, name in (
            line.split() for line in (ROOT / "SHA256SUMS").read_text().splitlines()
        )
    }
    if manifest.keys() != FILES or digest(TOKENIZER) != manifest["bpe.json"]:
        raise ValueError("Incomplete checkout manifest or tokenizer mismatch")
    for name in sorted(names):
        if name not in FILES or digest(source / name) != manifest[name]:
            raise ValueError(f"Checksum mismatch for {name}")


def load(source, name, device="cpu"):
    import torch

    from v2.model import Config, Decoder

    if name not in NAMES:
        raise ValueError("Unknown V2.1 model")
    data = torch.load(source / (name + ".pt"), map_location="cpu", weights_only=True)
    log = history(name)
    if (
        set(data) != {"config", "model", "step"}
        or data["step"] != log["steps"]
        or data["config"] != log["config"]
    ):
        raise ValueError(f"Unexpected checkpoint metadata for {name}")
    m = Decoder(Config(**data["config"]))
    m.load_state_dict(data["model"])
    if sum(x.numel() for x in m.parameters()) != log["params"]:
        raise ValueError(f"Unexpected parameter count for {name}")
    return m.to(device).eval()


def package(source):
    if {p.name for p in source.iterdir()} - FILES - {"SHA256SUMS"}:
        raise ValueError("Use a dedicated staging directory")
    configs = {}
    for n in NAMES:
        load(source, n)
        log = history(n)
        configs[n] = {
            k: log[k]
            for k in ("seed", "config", "params", "steps", "batch", "variant", "size")
        }
    (ROOT / "config.json").write_bytes((json.dumps(configs, indent=2) + "\n").encode())
    for f in EXTRAS:
        shutil.copyfile(TOKENIZER if f == "bpe.json" else ROOT / f, source / f)
    sums = "".join(f"{digest(source / name)}  {name}\n" for name in sorted(FILES))
    (ROOT / "SHA256SUMS").write_bytes(sums.encode())
    shutil.copyfile(ROOT / "SHA256SUMS", source / "SHA256SUMS")
    check(source)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("directory", type=Path)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument(
        "--package",
        action="store_true",
        help="Maintainers only. Rebuild release manifest",
    )
    mode.add_argument(
        "--rescore",
        action="store_true",
        help="Requires both prepared evaluation streams",
    )
    mode.add_argument("--model", choices=NAMES)
    p.add_argument("--prompt", default="Once upon a time")
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = p.parse_args()
    if args.package or args.rescore or args.model:
        import torch

        torch.set_num_threads(4)
    src = args.directory
    if args.package:
        package(src)
        return
    if args.model:
        from src.generation import stream
        from src.tokenizer import Tokenizer

        check(src, [args.model + ".pt"])
        model = load(src, args.model, args.device)
        print(
            args.prompt
            + "".join(
                stream(model, Tokenizer.load(str(TOKENIZER)), args.prompt, limit=64)
            )
        )
        return
    check(src)
    print(f"Verified {len(FILES)} payloads against the checkout")
    if args.rescore:
        from v2.metrics import score

        from .evaluate import evaluation_sets

        sets = evaluation_sets()
        for n in NAMES:
            model = load(src, n, args.device)
            for split, (docs, count) in sets.items():
                result = score(model, docs, count)[0]
                print(n, split, result["ppl"], flush=True)
                if (
                    abs(result["loss"] - read("scores")[n]["terminal"][split]["loss"])
                    > 1e-4
                ):
                    raise ValueError(f"Score drift in {n} on {split}")
            del model


if __name__ == "__main__":
    main()
