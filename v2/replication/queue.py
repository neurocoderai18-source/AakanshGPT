"""Run the V2.1 experiment schedules on one GPU. Restart this module after interruption."""

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

from v2 import train
from v2.corpus import digest

CK = Path("checkpoints/v21")
RESULTS = Path("v2/replication/results")
SEEDS = (42, 71, 113)
PLANS = {
    "xl": ("xl", "modern", 42, 30720, 512),
    "base_modern_71": ("base", "modern", 71, 12288, 256),
    "base_classic_71": ("base", "classic", 71, 12288, 256),
    "base_classic_113": ("base", "classic", 113, 12288, 256),
    "base_modern_113": ("base", "modern", 113, 12288, 256),
    "large_modern": ("large", "modern", 42, 30720, 256),
}


def execute(name):
    # Process-local redirection. The V2.0 source, logs and selected weights remain intact.
    if train.DEVICE != "cuda" or not train.torch.cuda.is_bf16_supported():
        raise RuntimeError("The recorded protocol requires a BF16-capable CUDA device")
    CK.mkdir(exist_ok=True, parents=True)
    RESULTS.mkdir(exist_ok=True, parents=True)
    if name == "xl" and not (CK / "xl.resume.pt").exists():
        if (train.CK / "xl.resume.pt").exists():
            import torch

            original = train.CK / "xl.resume.pt"
            saved = torch.load(original, map_location="cpu", weights_only=True)
            if saved["step"] != 256 or saved["log"]["history"][-1]["tokens"] != 2097152:
                raise ValueError(
                    "Use the original 256-step XL trial or a clean training checkout"
                )
            del saved
            for suffix in (".pt", ".resume.pt"):
                p = train.CK / ("xl" + suffix)
                dst = CK / p.name
                tmp = dst.with_suffix(".tmp")
                shutil.copyfile(p, tmp)
                assert digest(p) == digest(tmp)
                tmp.replace(dst)
            print("Resume XL at step 256 from", digest(original), flush=True)
    train.CK = CK
    # Keep corpus checks tied to the published input manifest.
    manifest = train.read("corpus")
    train.OUT = RESULTS
    train.write("corpus", manifest)
    size, variant, seed, steps, context = PLANS[name]
    if name == "xl" and not (CK / "xl.resume.pt").exists():
        # Fresh reproduction. Recreate the pilot boundary before continuing.
        train.fit(
            name,
            size,
            variant,
            steps=steps,
            seed=seed,
            context=context,
            interval=512,
            stop=256,
        )
    log = train.fit(
        name, size, variant, steps=steps, seed=seed, context=context, interval=512
    )
    assert log["history"][-1]["step"] == steps
    print("Completed", name, log["best"], flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--only", choices=list(PLANS))
    args = p.parse_args()
    if args.only:
        execute(args.only)
    else:
        for name in PLANS:
            print("Starting", name, flush=True)
            subprocess.run(
                [sys.executable, "-u", "-m", "v2.replication.queue", "--only", name],
                check=True,
            )


if __name__ == "__main__":
    main()
