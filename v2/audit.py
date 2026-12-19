"""Read-only local V1 audit. Requires the original private checkpoint archive."""

import hashlib
import json
import math
from pathlib import Path
from statistics import median

import torch

from evaluate import score
from src.generation import load
from src.quantization import unpack
from train import data

from .train import DEVICE, write


def main():
    rows = []
    for p in sorted(Path("results").glob("*.json")):
        d = json.loads(p.read_text())
        if not isinstance(d, dict) or "history" not in d:
            continue
        latest = torch.load(
            f"checkpoints/{p.stem}.pt", map_location="cpu", weights_only=True
        )
        selected = torch.load(
            f"checkpoints/{p.stem}.best.pt", map_location="cpu", weights_only=True
        )
        assert latest["stats"] == d and latest["step"] == d["steps"]
        assert (
            selected["step"]
            == d["best_step"]
            == min(d["history"], key=lambda r: r["valid"])["step"]
        )
        assert sum(v.numel() for v in selected["model"].values()) == d["params"]
        assert d["history"][-1]["tokens"] == d["batch"] * d["steps"]
        rows.append(
            {
                "run": p.stem,
                "config": d["config"],
                "params": d["params"],
                "seed": d["seed"],
                **d["history"][-1],
            }
        )
    test = data("bpe", "test", DEVICE)
    scores = {}
    for r in json.loads(Path("results/scores.json").read_text()):
        if r["model"] in ("nano", "small", "base", "large", "matched"):
            model = load(r["model"], DEVICE)
            check, _ = score(model, test)
            assert math.isclose(check["ppl"], r["ppl"], rel_tol=1e-4)
            scores[r["model"]] = check["ppl"]
    compressed = load("base", DEVICE)
    compressed.load_state_dict(
        unpack(
            torch.load("checkpoints/weights4.pt", map_location="cpu", weights_only=True)
        )
    )
    qscore = score(compressed, test)[0]
    speed = []
    for row in json.loads(Path("results/speed.json").read_text()):
        tps = row["length"] / median(t[1] for t in row["trials"])
        assert math.isclose(tps, row["tokens_s"])
        if row["sdpa"] and row["length"] == 224:
            speed.append(tps)
    write(
        "audit",
        dict(
            commit="446a2972c03e8558385698dfc44365c959ef80a9",
            base_sha256=hashlib.sha256(
                Path("checkpoints/base.best.pt").read_bytes()
            ).hexdigest(),
            runs=rows,
            total=sum(r["tokens"] for r in rows),
            duration=sum(r["seconds"] for r in rows),
            ppl=scores,
            optimized_tps=speed,
            int4=qscore,
            ratio=Path("checkpoints/weights32.pt").stat().st_size
            / Path("checkpoints/weights4.pt").stat().st_size,
        ),
    )


if __name__ == "__main__":
    main()
