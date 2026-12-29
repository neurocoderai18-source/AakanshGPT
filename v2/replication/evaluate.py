"""Score both endpoints and prepare fixed-budget inference weights after all fits."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from src.tokenizer import Tokenizer
from v2 import cache, samples
from v2.corpus import digest
from v2.metrics import bootstrap, documents, score
from v2.model import Config, Decoder
from v2.train import DEVICE, paired_order

from .analysis import (
    HISTORICAL,
    LARGE,
    NAMES,
    OLD,
    PAIRS,
    aggregate,
    ledger,
    read,
    validate,
    write,
)
from .holdout import DEST

STAGE = Path(".work/v21/release")


def evaluation_sets():
    manifest = read("confirmation")
    if (
        digest(DEST) != manifest["sha256"]
        or digest(Path("results/bpe.json")) != manifest["tokenizer_sha256"]
    ):
        raise ValueError("Rebuild the confirmation stream with the pinned tokenizer")
    ids = np.fromfile(DEST, dtype="<u2").astype("int64")
    if ids[-1] != 4095:
        raise ValueError("Missing terminal delimiter")
    docs = [
        torch.from_numpy(x[:-1])
        for x in np.split(ids, np.flatnonzero(ids == 4095) + 1)[:-1]
    ]
    assert (
        len(docs) == manifest["docs"] and sum(map(len, docs)) == manifest["content_ids"]
    )
    return {
        "confirmation": (docs, manifest["utf8"]),
        "final": (documents("final"), read("corpus", OLD)["final"]["utf8"]),
    }


def snapshot(name, log, endpoint):
    base = Path("checkpoints/v2" if name in HISTORICAL else "checkpoints/v21")
    path = base / (
        HISTORICAL.get(name, name) + (".resume.pt" if endpoint == "terminal" else ".pt")
    )
    state = torch.load(path, weights_only=True, map_location="cpu")
    expected = log["steps" if endpoint == "terminal" else "best"]
    if state["step"] != expected or log["config"] != state["config"]:
        raise ValueError(f"Wrong checkpoint for {name} at {expected}")
    if endpoint == "terminal" and log != state["log"]:
        raise ValueError(f"Resume history mismatch for {name}")
    return {k: state[k] for k in ("config", "step", "model")}


def decoder(state, device=DEVICE):
    model = Decoder(Config(**state["config"]))
    model.load_state_dict(state["model"])
    return model.eval().to(device)


def compare(parts):
    def arm(i):
        return np.mean([parts[p[i]] for p in PAIRS], axis=0)

    return {
        "base": bootstrap(arm(0), arm(1)),
        "large": bootstrap(*(parts[n] for n in LARGE)),
        "xl_512_minus_256": bootstrap(parts["xl_256"], parts["xl"]),
        "xl_256_minus_large_modern": bootstrap(parts["large_modern"], parts["xl_256"]),
    }


def evaluate(rerun=False):
    torch.set_num_threads(3)
    logs = validate()
    for log in logs.values():
        order = paired_order(
            log["seed"],
            log["steps"],
            log["batch"],
            log["config"]["context"],
            read("corpus")["train"]["positions"],
        )
        if hashlib.sha256(order.numpy().tobytes()).hexdigest() != log["order_sha256"]:
            raise ValueError("Unexpected training windows")
    sets = evaluation_sets()
    tok = Tokenizer.load("results/bpe.json")
    STAGE.mkdir(parents=True, exist_ok=True)
    endpoints = ("terminal", "selected")
    contributions = {e: {s: {} for s in sets} for e in endpoints}
    scores, runtime, outputs = {}, {}, {}
    for name in NAMES:
        log = logs[name]
        keys = [name, "xl_256"] if name == "xl" else [name]
        for key in keys:
            scores[key] = {}
        for endpoint in endpoints:
            state = snapshot(name, log, endpoint)
            if endpoint == "terminal":
                dest = STAGE / (name + ".pt")
                torch.save(state, dest)
                # Score an actual reload of the distributable file.
                state = torch.load(dest, weights_only=True, map_location="cpu")
            model = decoder(state)
            del state
            for key in keys:
                row = scores[key][endpoint] = {}
                for split, (docs, count) in sets.items():
                    row[split], contributions[endpoint][split][key], _ = score(
                        model, docs, count, context=256 if key == "xl_256" else None
                    )
                print(key, endpoint, row["confirmation"]["ppl"], flush=True)
            if not rerun and endpoint == "selected" and name in HISTORICAL:
                ref = read("quality", OLD)[HISTORICAL[name]]
                if abs(scores[name][endpoint]["final"]["loss"] - ref["loss"]) > 1e-4:
                    raise ValueError(f"V2.0 score drift for {name}")
            if endpoint == "terminal":
                if DEVICE == "cuda":
                    runtime[name] = [
                        cache.measure(model, cache.prefix(1, h), mode)
                        for h in sorted({256, model.c.context})
                        for mode in ("full", "dynamic", "static")
                    ]
                out = samples.generate(model, tok)
                outputs[name] = samples.summarize(out)
                write("samples_" + name, out)
            del model
    summary = aggregate(scores)
    for endpoint, splits in contributions.items():
        for split, parts in splits.items():
            summary[endpoint][split]["stories"] = compare(parts)
            write(
                f"stories_{endpoint}_{split}", {n: a.tolist() for n, a in parts.items()}
            )
    write("ledger", ledger(logs))
    write("scores", scores)
    write("comparison", summary)
    write("generation", outputs)
    if runtime:
        write("runtime", runtime)
    print(json.dumps(summary["terminal"]["confirmation"]["base"], indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--rerun",
        action="store_true",
        help="Allow independent retraining to differ from archived losses",
    )
    evaluate(parser.parse_args().rerun)
