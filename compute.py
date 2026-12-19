"""Exploratory comparison at a fixed 6 * parameter count * tokens proxy."""

from pathlib import Path
import json

from src.model import Config, SIZES
from train import train


def main():
    target = Config(*SIZES["nano"]).count() * 2000
    rows = []
    for size, spec in SIZES.items():
        params = Config(*spec).count()
        steps = round(target / params)
        result = train(size=size, name="compute_" + size, steps=steps, interval=steps)
        row = result["history"][-1]
        rows.append(
            {
                "size": size,
                "params": params,
                "proxy_FLOPs": 6 * params * row["tokens"],
                **row,
            }
        )
    Path("results/compute.json").write_text(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
