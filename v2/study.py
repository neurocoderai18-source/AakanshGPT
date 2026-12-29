"""Run after the training queue, with no other substantial GPU workloads."""

import argparse

from . import (
    cache,
    context,
    domain,
    metrics,
    overlap,
    quant,
    replay_graph,
    samples,
    summary,
)
from .train import OUT, read

STAGES = [
    (cache, "crossover"),
    (quant, "compression"),
    (metrics, "bridge"),
    (context, "long_context"),
    (samples, "generation"),
    (summary, "totals"),
    (domain, "domain"),
    (replay_graph, "launch"),
    (overlap, "overlap"),
]


def run(resume=False):
    for module, name in STAGES:
        if resume and (OUT / f"{name}.json").exists():
            if name != "compression" or "pareto" in read(name)[-1]:
                continue
        print("Evaluating", name, flush=True)
        module.main()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Only for interrupted evaluation in the same trained checkout",
    )
    run(parser.parse_args().resume)
