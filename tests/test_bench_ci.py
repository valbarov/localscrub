"""Unit tests for the statistics in scripts/bench_ci.py (bootstrap, McNemar).

Small, hand-checkable inputs only. numpy comes with the [ner] extra, not the
base install, so the bootstrap tests skip without it.
"""

import importlib.util
import math
import sys
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")

_PATH = Path(__file__).resolve().parents[1] / "scripts" / "bench_ci.py"
_spec = importlib.util.spec_from_file_location("bench_ci", _PATH)
bench_ci = importlib.util.module_from_spec(_spec)
sys.modules["bench_ci"] = bench_ci
_spec.loader.exec_module(bench_ci)


# --------------------------------------------------------------------------- McNemar


@pytest.mark.parametrize(
    ("b", "c", "expected"),
    [
        (0, 0, 1.0),  # no discordant pairs: no evidence
        (5, 0, 2 / 32),  # 2 * P(X <= 0), X ~ Bin(5, 1/2)
        (1, 9, 2 * 11 / 1024),  # 2 * (C(10,0) + C(10,1)) / 2^10
        (3, 3, 1.0),  # balanced: the doubled tail exceeds 1, capped
        (2, 4, 2 * 22 / 64),  # 2 * (1 + 6 + 15) / 2^6
    ],
)
def test_mcnemar_exact_known_values(b, c, expected):
    assert bench_ci.mcnemar_exact(b, c) == pytest.approx(expected)


def test_mcnemar_exact_is_symmetric_and_handles_large_counts():
    assert bench_ci.mcnemar_exact(7, 30) == bench_ci.mcnemar_exact(30, 7)
    p = bench_ci.mcnemar_exact(0, 2000)
    assert 0.0 < p < 1e-300 or p == 0.0  # exact arithmetic, no overflow error
    assert bench_ci.mcnemar_exact(1000, 1000) == 1.0


def test_mcnemar_rejects_negative_counts():
    with pytest.raises(ValueError):
        bench_ci.mcnemar_exact(-1, 3)


# --------------------------------------------------------------------------- resampling


def test_stratified_weights_keep_each_stratum_size():
    rng = np.random.default_rng(0)
    strata = np.array([1, 1, 1, 2, 2, 3])
    w = bench_ci.stratified_weights(rng, strata, 200)
    assert w.shape == (200, 6)
    assert np.all(w[:, :3].sum(axis=1) == 3)
    assert np.all(w[:, 3:5].sum(axis=1) == 2)
    assert np.all(w[:, 5] == 1)  # a one-note stratum is always drawn once


def test_weights_are_reproducible_from_the_seed():
    a = bench_ci.stratified_weights(np.random.default_rng(42), np.zeros(10), 50)
    b = bench_ci.stratified_weights(np.random.default_rng(42), np.zeros(10), 50)
    assert np.array_equal(a, b)


def test_cluster_weights_move_whole_clusters():
    rng = np.random.default_rng(1)
    clusters = np.array([7, 7, 7, 9])
    w = bench_ci.cluster_weights(rng, clusters, 100)
    assert np.all(w[:, 0] == w[:, 1]) and np.all(w[:, 1] == w[:, 2])
    assert np.all(w[:, 0] + w[:, 3] == 2)  # two clusters drawn per resample


# --------------------------------------------------------------------------- metrics


def _table(rows):
    """(n_notes, 1 scope, FIELDS) from per-note (gold, red, rtp, stp, rfp, sfp)."""
    return np.array(rows, dtype=float)[:, None, :]


def test_derive_matches_the_evaluation_definitions():
    # 10 gold, 8 redacted, 7 relaxed TP, 6 strict TP, 1 relaxed FP, 2 strict FP
    m = bench_ci.derive(np.array([10, 8, 7, 6, 1, 2], dtype=float))
    assert m["redaction_recall"] == pytest.approx(0.8)
    assert m["relaxed_recall"] == pytest.approx(0.7)
    assert m["relaxed_precision"] == pytest.approx(7 / 8)
    p, r = 6 / 8, 6 / 10
    assert m["strict_f1"] == pytest.approx(2 * p * r / (p + r))


def test_derive_is_nan_where_undefined():
    m = bench_ci.derive(np.zeros(6))
    assert all(math.isnan(float(v)) for v in m.values())


def test_percentile_ci_constant_and_empty():
    assert bench_ci.percentile_ci(np.full(100, 0.25)) == (0.25, 0.25)
    assert bench_ci.percentile_ci(np.array([np.nan, np.nan])) == (None, None)


def test_bootstrap_two_notes_recall_distribution():
    # note A: 1/1 redacted, note B: 0/1. Resampling two notes gives recall
    # 1, 0.5 or 0 with probabilities 1/4, 1/2, 1/4: the 95% interval is [0, 1].
    x = _table([[1, 1, 1, 1, 0, 0], [1, 0, 0, 0, 0, 0]])
    rng = np.random.default_rng(3)
    out = bench_ci.bootstrap(
        {"s": x}, lambda n: bench_ci.stratified_weights(rng, np.zeros(2), n), n_boot=4000
    )
    rec = out["s"]["redaction_recall"][:, 0]
    assert set(np.unique(rec)) <= {0.0, 0.5, 1.0}
    assert np.mean(rec == 0.5) == pytest.approx(0.5, abs=0.04)
    assert bench_ci.percentile_ci(rec) == (0.0, 1.0)


def test_bootstrap_is_cluster_level_not_span_level():
    # One note with 2 of 2 spans redacted and one with 0 of 98: resampling
    # spans would give a CI around 0.02 of width ~0.05; resampling notes
    # gives recall 0, ~0.02 or 1, so the upper bound reaches 1.
    x = _table([[2, 2, 2, 2, 0, 0], [98, 0, 0, 0, 0, 0]])
    rng = np.random.default_rng(5)
    out = bench_ci.bootstrap(
        {"s": x}, lambda n: bench_ci.stratified_weights(rng, np.zeros(2), n), n_boot=2000
    )
    lo, hi = bench_ci.percentile_ci(out["s"]["redaction_recall"][:, 0])
    assert lo == 0.0 and hi == 1.0


def test_paired_bootstrap_shares_resamples():
    # system b equals a on every note: every resampled difference is exactly 0
    x = _table([[3, 2, 2, 1, 1, 0], [4, 4, 3, 3, 0, 1], [2, 0, 0, 0, 2, 2]])
    rng = np.random.default_rng(11)
    out = bench_ci.bootstrap(
        {"a": x, "b": x.copy()},
        lambda n: bench_ci.stratified_weights(rng, np.zeros(3), n),
        n_boot=500,
        chunk=128,  # several chunks: the shared rows must hold across chunks
    )
    diff = out["a"]["redaction_recall"][:, 0] - out["b"]["redaction_recall"][:, 0]
    assert diff.shape == (500,)
    assert np.all(diff == 0)


def test_paired_difference_ci_excludes_zero_for_a_consistent_gain():
    # a redacts one more span than b in every one of 20 notes
    a = _table([[5, 4, 4, 4, 0, 0]] * 20)
    b = _table([[5, 3, 3, 3, 0, 0]] * 20)
    rng = np.random.default_rng(2)
    out = bench_ci.bootstrap(
        {"a": a, "b": b}, lambda n: bench_ci.stratified_weights(rng, np.zeros(20), n), n_boot=500
    )
    diff = out["a"]["redaction_recall"][:, 0] - out["b"]["redaction_recall"][:, 0]
    assert bench_ci.percentile_ci(diff) == pytest.approx((0.2, 0.2))


# --------------------------------------------------------------------------- fragments


def _entry(spans, notes):
    """A run entry as load_runs builds it: one seed, note ids n0, n1, ..."""
    span_rows = [
        {
            "corpus": "c",
            "seed": 1,
            "note_id": f"n{i}",
            "span_index": j,
            "type": t,
            "redacted": red,
            "redacted_alnum": alnum,
            "relaxed_hit": rhit,
            "strict_hit": shit,
        }
        for j, (i, t, red, alnum, rhit, shit) in enumerate(spans)
    ]
    note_rows = [
        {
            "corpus": "c",
            "seed": 1,
            "note_id": f"n{i}",
            "seconds": 0.1,
            "n_removed": removed,
            "n_removed_outside_gold": outside,
            "fp_relaxed": rfp,
            "fp_strict": sfp,
            "fp_relaxed_on_gold": on_gold,
            "fp_relaxed_by_type": {"NAME": rfp} if rfp else {},
            "fp_strict_by_type": {"NAME": sfp} if sfp else {},
            **({"openmed_unmapped": unmapped} if unmapped else {}),
        }
        for i, (removed, outside, rfp, sfp, on_gold, unmapped) in enumerate(notes)
    ]
    return {"spans": span_rows, "notes": note_rows, "meta": [{"machine": {}}]}


# native: a name masked in two parts (space left: not redacted, alnum yes; the
# second part is a relaxed FP on gold) and a date masked whole; plus an age
NATIVE = _entry(
    [(0, "NAME", False, True, True, False), (1, "DATE", True, True, True, True)],
    [(3, 1, 1, 2, 1, {"age": 1}), (1, 0, 0, 0, 0, None)],
)
# cascade: both spans masked whole
CASCADE = _entry(
    [(0, "NAME", True, True, True, True), (1, "DATE", True, True, True, True)],
    [(1, 0, 0, 0, 0, None), (1, 0, 0, 0, 0, None)],
)


def test_fragment_table_uses_alnum_redaction_and_drops_on_gold_fps():
    keys = [("c", 1, "n0"), ("c", 1, "n1")]
    x = bench_ci.fragment_table(NATIVE, keys)
    assert x.shape == (2, 1, len(bench_ci.FIELDS))
    m = bench_ci.derive(x.sum(axis=0))
    assert m["redaction_recall"][0] == 1.0  # both spans: every letter and digit removed
    assert m["relaxed_precision"][0] == 1.0  # the one relaxed FP overlaps its gold span
    plain = bench_ci.derive(bench_ci.build_table(NATIVE, keys, ["NAME", "DATE"]).sum(axis=0))
    assert plain["redaction_recall"][0] == 0.5
    assert plain["relaxed_precision"][0] == pytest.approx(2 / 3)


def test_fragment_fields_are_optional():
    assert bench_ci.has_fragment_fields(NATIVE)
    old = {
        "spans": [{k: v for k, v in r.items() if k != "redacted_alnum"} for r in NATIVE["spans"]],
        "notes": NATIVE["notes"],
    }
    assert not bench_ci.has_fragment_fields(old)
    assert not bench_ci.has_fragment_fields({"spans": [], "notes": []})


def test_overmasking_counts_outside_gold_and_unmapped_labels():
    m = bench_ci.overmasking(NATIVE)
    assert m == {
        "removed": 4,
        "removed_outside_gold": 1,
        "share_outside_gold": 0.25,
        "unmapped_by_label": {"age": 1},
    }
    no_field = {
        "notes": [
            {k: v for k, v in r.items() if k != "n_removed_outside_gold"} for r in NATIVE["notes"]
        ]
    }
    assert bench_ci.overmasking(no_field) is None


def test_analyze_group_reports_the_openmed_comparisons():
    res = bench_ci.analyze_group(
        "c", {"openmed-native": NATIVE, "ner-openmed": CASCADE}, n_boot=200
    )
    assert res["systems"] == ["openmed-native", "ner-openmed"]
    (pair,) = res["paired"]
    assert (pair["a"], pair["b"]) == ("ner-openmed", "openmed-native")
    assert pair["diff"] == 0.5 and pair["spans_only_a"] == 1 and pair["spans_only_b"] == 0
    (frag_pair,) = res["fragments"]["paired"]
    assert frag_pair["diff"] == 0.0 and frag_pair["ci"] == [0.0, 0.0]
    native = res["fragments"]["systems"]["openmed-native"]
    assert native["redaction_recall"]["point"] == 0.5
    assert native["redaction_recall_alnum"]["point"] == 1.0
    assert native["fp_relaxed_on_gold"] == 1
    assert res["overmasking"]["openmed-native"]["unmapped_by_label"] == {"age": 1}
    md = bench_ci.markdown([res], 200)
    assert "Fragment sensitivity" in md and "masks text the gold does not annotate" in md


def test_openmed_comparisons_are_listed():
    pairs = set(bench_ci.COMPARISONS)
    assert {
        ("ner-openmed", "openmed-native"),
        ("ner", "ner-openmed"),
        ("ner", "openmed-native"),
    } <= pairs


def test_llm_comparisons_are_listed():
    pairs = set(bench_ci.COMPARISONS)
    assert {
        ("ner-llm", "ner"),
        ("llm", "stage1"),
        ("ner", "llm"),
        ("ner-llm", "llm"),
        ("ner-llm", "ner-openmed"),
    } <= pairs
    # each pair once, in one direction only
    assert len(pairs) == len(bench_ci.COMPARISONS)
    assert not {(b, a) for a, b in pairs} & pairs


def test_analyze_group_reports_the_llm_comparisons_with_their_sign():
    # CASCADE redacts both spans, NATIVE one of two (redaction recall 1.0 vs 0.5)
    entries = {
        "stage1": NATIVE,
        "ner": NATIVE,
        "ner-openmed": NATIVE,
        "llm": CASCADE,
        "ner-llm": CASCADE,
    }
    res = bench_ci.analyze_group("c", entries, n_boot=200)
    diffs = {(p["a"], p["b"]): p["diff"] for p in res["paired"]}
    assert diffs[("llm", "stage1")] == 0.5
    assert diffs[("ner-llm", "ner")] == 0.5
    assert diffs[("ner", "llm")] == -0.5
    assert diffs[("ner-llm", "llm")] == 0.0
    assert diffs[("ner-llm", "ner-openmed")] == 0.5
    md = bench_ci.markdown([res], 200)
    assert "| ner − llm | -0.5000" in md and "| ner-llm − ner-openmed | +0.5000" in md
