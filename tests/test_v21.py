"""V2.1 checks use published summaries only. No model files or network needed."""

import math
from copy import deepcopy

import pytest

from v2.replication.analysis import (
    PAIRS,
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
