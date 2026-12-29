"""V2.1 checks use published summaries only. No model files or network needed."""

import math
from copy import deepcopy

import pytest

from v2.replication.analysis import (
    PAIRS,
    NAMES,
    OLD,
    aggregate,
    ledger,
    validate,
    check_order,
    history,
    paired_stats,
    read,
)


def test_paired_uncertainty():
    observed = paired_stats([-0.04, -0.06, -0.05])
    assert observed["mean"] == pytest.approx(-0.05)
    assert observed["sd"] == pytest.approx(0.01)
    assert observed["geometric_ppl_ratio"] == pytest.approx(math.exp(-0.05))
    assert observed["t95"] == pytest.approx([-0.07484138, -0.02515862])
    assert observed["lower"] == 3
    with pytest.raises(ValueError):
        paired_stats([-0.04, -0.06])


def test_reject_unmatched_history():
    left, right = (history(k) for k in PAIRS[0])
    check_order(left, right)
    altered = deepcopy(right)
    altered["history"][-1]["lr"] = 1
    with pytest.raises(ValueError, match="history"):
        check_order(left, altered)
    right["order_sha256"] = "different order"
    with pytest.raises(ValueError, match="order"):
        check_order(left, right)


def test_confirmation_provenance():
    c = read("confirmation")
    original = read("corpus")
    assert c["docs"] == original["final"]["docs"] == 1024
    assert c["source_sha256"] == original["prefix_sha256"]
    assert c["sha256"] not in [original[n]["sha256"] for n in ("train", "dev", "final")]
    assert c["content_ids"] == 239132 and c["utf8"] == 939216


def test_full_budget_and_accounting():
    logs = validate()
    costs = ledger(logs)
    assert costs == read("ledger")
    assert costs["added_tokens"] == 4 * 100663296 + 2 * 251658240 - 2097152
    assert (
        costs["cumulative_tokens"]
        == costs["added_tokens"] + read("totals", OLD)["tokens"]
    )
    assert costs["cumulative_fits"] == 50
    assert costs["rows"]["xl"]["params"] == 50481216
    assert all(
        r["added_tokens"] == 0
        for n, r in costs["rows"].items()
        if n.endswith("_42") or n == "large_classic"
    )


def test_recompute_paired_effects_and_document_losses():
    scores = read("scores")
    comparison = read("comparison")
    for endpoint, sets in aggregate(scores).items():
        for split, results in sets.items():
            stored = comparison[endpoint][split]
            for key, value in results.items():
                assert value == stored[key]
            parts = read(f"stories_{endpoint}_{split}")
            for name in [*NAMES, "xl_256"]:
                rows = parts[name]
                assert len(rows) == 1024 and [r[1] for r in rows] == [
                    r[1] for r in parts["xl"]
                ]
                count = sum(r[1] for r in rows)
                score = scores[name][endpoint][split]
                assert count == score["n"]
                assert sum(r[0] for r in rows) / count == pytest.approx(
                    score["loss"], abs=1e-8
                )
                assert math.exp(score["loss"]) == pytest.approx(score["ppl"])
            assert stored["base"]["mean"] == pytest.approx(
                stored["stories"]["base"]["loss_delta"]
            )
            assert stored["large_delta"] == pytest.approx(
                stored["stories"]["large"]["loss_delta"]
            )


def test_checkout_manifests():
    from pathlib import Path
    from v2.replication.release import FILES, ROOT, check

    assert {
        line.split()[1] for line in (ROOT / "SHA256SUMS").read_text().splitlines()
    } == FILES
    check(ROOT, ["config.json", "MODEL_CARD.md", "report.pdf"])
    check(Path("results"), ["bpe.json"])
    with pytest.raises(ValueError, match="Checksum"):
        check(ROOT, ["unexpected.pt"])
