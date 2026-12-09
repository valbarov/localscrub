"""Bootstrap confidence intervals and paired comparisons over bench_spans.py outputs.

Reads every finished run under ``<bench>/runs/<system>/`` (a run is finished
when its ``.meta.json`` exists) and writes ``<bench>/stats/stats.json`` and
``<bench>/stats/summary.md``:

    uv run --extra ner python scripts/bench_ci.py data/benchmarks/2026-12-07-stats

Method, stated in the summary as well:

- Metrics: redaction recall (every character of the gold span removed),
  relaxed recall and precision (type + overlap), strict F1 (type + exact
  boundaries), micro-averaged, overall and per entity type; exactly the
  definitions of ``localscrub.evaluation``.
- 95% percentile bootstrap, 10,000 resamples, fixed RNG seed. The
  resampling unit is the note (a cluster of spans): spans in one note share
  text, template and context, so resampling spans would understate the
  variance. For a corpus pooled over several generation seeds the resample is
  stratified by seed (each resample keeps 500 notes per seed).
- Paired comparisons use the same resampled notes for both systems; the CI is
  that of the difference in redaction recall. As a secondary statistic, an
  exact two-sided McNemar test on the span-level discordant pairs; it treats
  spans as independent, which they are not (they cluster within notes), so
  its p-value is optimistic and the paired bootstrap CI is the primary result.
- MTSamples injection: the gold marks only the injected identifiers, while
  the authentic transcription prose still holds unlabeled names, dates and
  places, so relaxed precision there is a lower bound. Notes generated from
  different seeds can reuse a source transcript; a sensitivity row clusters
  them by source transcript instead of by note.

Outputs hold counts and rates only, never note text.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import zlib
from collections import defaultdict
from fractions import Fraction
from pathlib import Path

import numpy as np

N_BOOT = 10_000
RNG_SEED = 20261207
LEVEL = 0.95
CHUNK = 500
METRICS = ("redaction_recall", "relaxed_recall", "relaxed_precision", "strict_f1")
#: per scope (overall or one type): the per-note counts every metric derives from
FIELDS = ("gold", "redacted", "relaxed_tp", "strict_tp", "relaxed_fp", "strict_fp")
SYSTEM_ORDER = ("stage1", "presidio", "openmed-native", "ner", "ner-openmed", "llm", "ner-llm")
GROUP_ORDER = ("template", "mtsamples", "meddeid-us-150")
GROUP_LABEL = {
    "template": "Template corpus",
    "mtsamples": "MTSamples injection",
    # the en-US notes of MedDeID data/test.jsonl; the dev files built from
    # train.jsonl (data/corpora/meddeid-dev-us*.jsonl) are not results
    "meddeid-us-150": "MedDeID en-US test set (seen during development)",
}
#: (a, b): report a - b
COMPARISONS = (
    ("ner", "stage1"),
    ("ner", "presidio"),
    ("presidio", "stage1"),
    ("llm", "stage1"),
    ("llm", "presidio"),
    ("ner-llm", "ner"),
    ("ner-llm", "llm"),
    ("ner-llm", "presidio"),
    # the small CPU classifier against the 14B LLM, each over stage 1
    ("ner", "llm"),
    # the OpenMed 44M checkpoint: same weights, different surrounding code
    ("ner-openmed", "openmed-native"),
    ("ner", "ner-openmed"),
    ("ner", "openmed-native"),
    ("ner-llm", "ner-openmed"),
)
LOWER_BOUND_PRECISION = {"mtsamples"}


# --------------------------------------------------------------------------- statistics


def mcnemar_exact(b: int, c: int) -> float:
    """Exact two-sided McNemar p-value for ``b`` and ``c`` discordant pairs.

    Under H0 each discordant pair falls either way with probability 1/2, so
    p = 2 * P(Binomial(b + c, 1/2) <= min(b, c)), capped at 1.
    """
    if b < 0 or c < 0:
        raise ValueError("counts must not be negative")
    n = b + c
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(min(b, c) + 1))
    return float(min(Fraction(1), Fraction(2 * tail, 2**n)))


def stratified_weights(rng: np.random.Generator, strata: np.ndarray, size: int) -> np.ndarray:
    """``size`` bootstrap resamples as per-note counts, shape (size, n_notes).

    Notes are drawn with replacement within each stratum, as many as the
    stratum holds, so each row sums to the stratum sizes.
    """
    strata = np.asarray(strata)
    weights = np.zeros((size, strata.size))
    for label in np.unique(strata):
        idx = np.flatnonzero(strata == label)
        weights[:, idx] = rng.multinomial(idx.size, np.full(idx.size, 1.0 / idx.size), size=size)
    return weights


def cluster_weights(rng: np.random.Generator, clusters: np.ndarray, size: int) -> np.ndarray:
    """Resample whole clusters with replacement; a note's weight is its cluster's count."""
    labels, inverse = np.unique(np.asarray(clusters), return_inverse=True)
    counts = rng.multinomial(labels.size, np.full(labels.size, 1.0 / labels.size), size=size)
    return counts[:, inverse].astype(float)


def derive(sums: np.ndarray) -> dict[str, np.ndarray]:
    """Metrics from summed counts; ``sums[..., j]`` follows ``FIELDS``. NaN where undefined."""
    gold, red, rtp, stp, rfp, sfp = (sums[..., j] for j in range(len(FIELDS)))
    with np.errstate(divide="ignore", invalid="ignore"):
        return {
            "redaction_recall": np.where(gold > 0, red / gold, np.nan),
            "relaxed_recall": np.where(gold > 0, rtp / gold, np.nan),
            "relaxed_precision": np.where(rtp + rfp > 0, rtp / (rtp + rfp), np.nan),
            # 2PR/(P+R) = 2tp / (2tp + fp + fn), fn = gold - tp
            "strict_f1": np.where(stp + sfp + gold > 0, 2 * stp / (stp + sfp + gold), np.nan),
        }


def percentile_ci(samples: np.ndarray, level: float = LEVEL) -> tuple[float | None, float | None]:
    """Percentile interval of the finite samples; (None, None) if there are none."""
    finite = np.asarray(samples, dtype=float)
    finite = finite[np.isfinite(finite)]
    if finite.size == 0:
        return None, None
    tail = (1 - level) / 2 * 100
    lo, hi = np.percentile(finite, [tail, 100 - tail])
    return float(lo), float(hi)


def bootstrap(
    tables: dict[str, np.ndarray],
    weight_fn,
    n_boot: int = N_BOOT,
    chunk: int = CHUNK,
) -> dict[str, dict[str, np.ndarray]]:
    """Resampled metrics for several systems on the same notes, with shared resamples.

    ``tables[system]`` has shape (n_notes, n_scopes, len(FIELDS)) with rows in
    the same note order for every system. ``weight_fn(size)`` returns a
    (size, n_notes) weight matrix. Returns metric -> (n_boot, n_scopes) per system.
    """
    out: dict[str, dict[str, list[np.ndarray]]] = {s: {m: [] for m in METRICS} for s in tables}
    done = 0
    while done < n_boot:
        size = min(chunk, n_boot - done)
        w = weight_fn(size)
        for system, x in tables.items():
            sums = (w @ x.reshape(x.shape[0], -1)).reshape(size, *x.shape[1:])
            for metric, values in derive(sums).items():
                out[system][metric].append(values)
        done += size
    return {s: {m: np.concatenate(v) for m, v in ms.items()} for s, ms in out.items()}


# --------------------------------------------------------------------------- loading


def load_runs(runs: Path) -> dict[tuple[str, str], dict]:
    """(system, corpus kind) -> notes and spans of every finished run, pooled over seeds."""
    found: dict[tuple[str, str], dict] = defaultdict(lambda: {"notes": [], "spans": [], "meta": []})
    for meta_path in sorted(runs.glob("*/*.meta.json")):
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if meta.get("limit"):
            continue  # smoke tests are not results
        stem = meta_path.name.removesuffix(".meta.json")
        folder = meta_path.parent
        entry = found[(meta["system"], meta["corpus"])]
        entry["meta"].append(meta)
        for kind in ("notes", "spans"):
            with (folder / f"{stem}.{kind}.jsonl").open(encoding="utf-8") as fh:
                entry[kind].extend(json.loads(line) for line in fh if line.strip())
    return dict(found)


def note_key(row: dict) -> tuple[str, int, str]:
    return (row["corpus"], -1 if row["seed"] is None else row["seed"], row["note_id"])


def build_table(entry: dict, keys: list, types: list[str]) -> np.ndarray:
    """(n_notes, 1 + n_types, len(FIELDS)) counts; scope 0 is the overall total."""
    index = {k: i for i, k in enumerate(keys)}
    scope = {t: j + 1 for j, t in enumerate(types)}
    x = np.zeros((len(keys), 1 + len(types), len(FIELDS)))
    f = {name: j for j, name in enumerate(FIELDS)}
    for row in entry["spans"]:
        i = index[note_key(row)]
        for s in (0, scope[row["type"]]):
            x[i, s, f["gold"]] += 1
            x[i, s, f["redacted"]] += row["redacted"]
            x[i, s, f["relaxed_tp"]] += row["relaxed_hit"]
            x[i, s, f["strict_tp"]] += row["strict_hit"]
    for row in entry["notes"]:
        i = index[note_key(row)]
        for mode in ("relaxed", "strict"):
            for t, n in row[f"fp_{mode}_by_type"].items():
                x[i, 0, f[f"{mode}_fp"]] += n
                x[i, scope[t], f[f"{mode}_fp"]] += n
    return x


def has_fragment_fields(entry: dict) -> bool:
    """True if the run records the fragment sensitivity fields (newer bench_spans.py runs)."""
    return bool(entry["spans"]) and (
        all("redacted_alnum" in r for r in entry["spans"])
        and all("fp_relaxed_on_gold" in r for r in entry["notes"])
    )


def fragment_table(entry: dict, keys: list) -> np.ndarray:
    """(n_notes, 1, len(FIELDS)) overall counts under the fragment sensitivity rules.

    ``redacted`` counts a gold span when every letter and digit in it is
    removed (``redacted_alnum``), and ``relaxed_fp`` leaves out false positives
    that overlap a gold span of their own type (``fp_relaxed_on_gold``: the
    second fragment of a name masked in parts, or a duplicate).
    """
    index = {k: i for i, k in enumerate(keys)}
    f = {name: j for j, name in enumerate(FIELDS)}
    x = np.zeros((len(keys), 1, len(FIELDS)))
    for row in entry["spans"]:
        i = index[note_key(row)]
        x[i, 0, f["gold"]] += 1
        x[i, 0, f["redacted"]] += row["redacted_alnum"]
        x[i, 0, f["relaxed_tp"]] += row["relaxed_hit"]
        x[i, 0, f["strict_tp"]] += row["strict_hit"]
    for row in entry["notes"]:
        i = index[note_key(row)]
        x[i, 0, f["relaxed_fp"]] += row["fp_relaxed"] - row["fp_relaxed_on_gold"]
        x[i, 0, f["strict_fp"]] += row["fp_strict"]
    return x


def overmasking(entry: dict) -> dict | None:
    """Masked intervals that overlap no gold span, and unmapped labels; None if not recorded."""
    rows = entry["notes"]
    if not rows or not all("n_removed_outside_gold" in r for r in rows):
        return None
    unmapped: dict[str, int] = defaultdict(int)
    for r in rows:
        for key, counts in r.items():
            if key.endswith("_unmapped"):
                for label, n in counts.items():
                    unmapped[label] += n
    removed = sum(r["n_removed"] for r in rows)
    outside = sum(r["n_removed_outside_gold"] for r in rows)
    return {
        "removed": removed,
        "removed_outside_gold": outside,
        "share_outside_gold": round(outside / removed, 4) if removed else None,
        "unmapped_by_label": dict(sorted(unmapped.items(), key=lambda kv: (-kv[1], kv[0]))),
    }


def group_rng(*parts: object) -> np.random.Generator:
    tag = zlib.crc32("/".join(str(p) for p in parts).encode())
    return np.random.default_rng([RNG_SEED, tag])


# --------------------------------------------------------------------------- analysis


def summarize(samples: dict[str, np.ndarray], point: dict[str, np.ndarray], j: int) -> dict:
    out = {}
    for metric in METRICS:
        value = point[metric][j]
        lo, hi = percentile_ci(samples[metric][:, j])
        out[metric] = {
            "point": None if not np.isfinite(value) else round(float(value), 4),
            "ci": [None if lo is None else round(lo, 4), None if hi is None else round(hi, 4)],
        }
    return out


def analyze_group(group: str, entries: dict[str, dict], n_boot: int) -> dict:
    systems = [s for s in SYSTEM_ORDER if s in entries] + sorted(
        s for s in entries if s not in SYSTEM_ORDER
    )
    key_sets = {s: sorted({note_key(r) for r in entries[s]["notes"]}) for s in systems}
    keys = sorted(set().union(*key_sets.values()))
    incomplete = [s for s in systems if key_sets[s] != keys]
    for s in incomplete:
        # a run still in progress: compare only systems that saw every note
        print(f"  {group}: {s} has {len(key_sets[s])} of {len(keys)} notes; left out", flush=True)
    systems = [s for s in systems if s not in incomplete]
    if not systems:
        raise SystemExit(f"{group}: no system covers all {len(keys)} notes")
    types_present = set()
    for s in systems:
        types_present |= {r["type"] for r in entries[s]["spans"]}
        for r in entries[s]["notes"]:
            types_present |= set(r["fp_relaxed_by_type"]) | set(r["fp_strict_by_type"])
    from localscrub.entities import EntityType

    types = [t.value for t in EntityType if t.value in types_present]
    scopes = ["ALL", *types]
    tables = {s: build_table(entries[s], keys, types) for s in systems}
    gold0 = tables[systems[0]][:, :, 0]
    for s in systems:
        if not np.array_equal(tables[s][:, :, 0], gold0):
            raise SystemExit(f"{group}: {s} has different gold spans than {systems[0]}")
    seeds = np.array([k[1] for k in keys])

    result: dict = {
        "group": group,
        "systems": systems,
        "notes": len(keys),
        "spans": int(gold0[:, 0].sum()),
        "seeds": sorted({int(s) for s in seeds if s >= 0}),
        "gold_by_type": {t: int(gold0[:, j + 1].sum()) for j, t in enumerate(types)},
        "pooled": {},
        "per_seed": {},
        "paired": [],
    }

    def run(subset: np.ndarray, weights_for) -> tuple[dict, dict, dict]:
        sub_tables = {s: t[subset] for s, t in tables.items()}
        samples = bootstrap(sub_tables, weights_for, n_boot=n_boot)
        res = {}
        for s in systems:
            point = derive(sub_tables[s].sum(axis=0))
            res[s] = {scope: summarize(samples[s], point, j) for j, scope in enumerate(scopes)}
        return res, samples, sub_tables

    rng = group_rng(group, "pooled")
    everything = np.arange(len(keys))
    pooled, samples, _ = run(everything, lambda n: stratified_weights(rng, seeds, n))
    result["pooled"] = pooled

    # paired comparisons on the pooled resamples (the same rows for every system)
    span_index = {
        s: {(*note_key(r), r["span_index"]): bool(r["redacted"]) for r in entries[s]["spans"]}
        for s in systems
    }
    total_gold = gold0[:, 0].sum()
    for a, b in COMPARISONS:
        if a not in tables or b not in tables:
            continue
        diff = samples[a]["redaction_recall"][:, 0] - samples[b]["redaction_recall"][:, 0]
        point = (tables[a][:, 0, 1].sum() - tables[b][:, 0, 1].sum()) / total_gold
        lo, hi = percentile_ci(diff)
        only_a = sum(1 for k, v in span_index[a].items() if v and not span_index[b][k])
        only_b = sum(1 for k, v in span_index[b].items() if v and not span_index[a][k])
        notes_a = notes_b = 0
        for i in range(len(keys)):
            ra, rb = tables[a][i, 0, 1], tables[b][i, 0, 1]
            notes_a += ra > rb
            notes_b += rb > ra
        result["paired"].append(
            {
                "a": a,
                "b": b,
                "metric": "redaction_recall",
                "diff": round(float(point), 4),
                "ci": [round(lo, 4), round(hi, 4)],
                "spans_only_a": only_a,
                "spans_only_b": only_b,
                "mcnemar_exact_p": mcnemar_exact(only_a, only_b),
                "notes_a_better": int(notes_a),
                "notes_b_better": int(notes_b),
            }
        )

    # sensitivity: masking in fragments (systems whose runs record the fields)
    frag = [s for s in systems if has_fragment_fields(entries[s])]
    if frag:
        f_tables = {s: fragment_table(entries[s], keys) for s in frag}
        rng_f = group_rng(group, "fragments")
        f_samples = bootstrap(
            f_tables, lambda n: stratified_weights(rng_f, seeds, n), n_boot=n_boot
        )
        result["fragments"] = {"systems": {}, "paired": []}
        for s in frag:
            cell = summarize(f_samples[s], derive(f_tables[s].sum(axis=0)), 0)
            result["fragments"]["systems"][s] = {
                "redaction_recall": pooled[s]["ALL"]["redaction_recall"],
                "redaction_recall_alnum": cell["redaction_recall"],
                "relaxed_precision": pooled[s]["ALL"]["relaxed_precision"],
                "relaxed_precision_without_on_gold_fp": cell["relaxed_precision"],
                "fp_relaxed": int(sum(r["fp_relaxed"] for r in entries[s]["notes"])),
                "fp_relaxed_on_gold": int(
                    sum(r["fp_relaxed_on_gold"] for r in entries[s]["notes"])
                ),
            }
        for a, b in COMPARISONS:
            if a in f_tables and b in f_tables:
                diff = (
                    f_samples[a]["redaction_recall"][:, 0] - f_samples[b]["redaction_recall"][:, 0]
                )
                lo, hi = percentile_ci(diff)
                point = (f_tables[a][:, 0, 1].sum() - f_tables[b][:, 0, 1].sum()) / total_gold
                result["fragments"]["paired"].append(
                    {
                        "a": a,
                        "b": b,
                        "metric": "redaction_recall_alnum",
                        "diff": round(float(point), 4),
                        "ci": [round(lo, 4), round(hi, 4)],
                    }
                )
    masking = {s: overmasking(entries[s]) for s in systems}
    result["overmasking"] = {s: m for s, m in masking.items() if m is not None}

    if len(result["seeds"]) > 1:
        for seed in result["seeds"]:
            subset = np.flatnonzero(seeds == seed)
            rng_s = group_rng(group, "seed", seed)
            per, _, _ = run(
                subset,
                lambda n, k=subset.size, r=rng_s: stratified_weights(r, np.zeros(k), n),
            )
            result["per_seed"][str(seed)] = {s: per[s]["ALL"] for s in systems}
        result["seed_spread"] = {
            s: {
                m: _spread([result["per_seed"][k][s][m]["point"] for k in result["per_seed"]])
                for m in METRICS
            }
            for s in systems
        }

    # sensitivity: MTSamples notes from different seeds can share a source transcript
    sources = [r.get("source_index") for r in entries[systems[0]]["notes"]]
    if all(v is not None for v in sources) and sources:
        by_key = {note_key(r): r["source_index"] for r in entries[systems[0]]["notes"]}
        clusters = np.array([by_key[k] for k in keys])
        unique = np.unique(clusters).size
        rng_c = group_rng(group, "transcript-cluster")
        sens, s_samples, _ = run(everything, lambda n: cluster_weights(rng_c, clusters, n))
        result["transcript_clustered"] = {
            "unique_transcripts": int(unique),
            "notes": len(keys),
            "redaction_recall": {s: sens[s]["ALL"]["redaction_recall"] for s in systems},
            "paired": [],
        }
        for a, b in COMPARISONS:
            if a in tables and b in tables:
                ra = s_samples[a]["redaction_recall"][:, 0]
                lo, hi = percentile_ci(ra - s_samples[b]["redaction_recall"][:, 0])
                result["transcript_clustered"]["paired"].append(
                    {"a": a, "b": b, "ci": [round(lo, 4), round(hi, 4)]}
                )

    result["timing"] = {s: _timing(entries[s]) for s in systems}
    return result


def _spread(values: list[float | None]) -> dict[str, float | None]:
    vals = [v for v in values if v is not None]
    if not vals:
        return {"min": None, "max": None, "sd": None}
    return {
        "min": min(vals),
        "max": max(vals),
        "sd": round(statistics.stdev(vals), 4) if len(vals) > 1 else None,
    }


def _timing(entry: dict) -> dict[str, object]:
    seconds = [r["seconds"] for r in entry["notes"]]
    metas = entry["meta"]
    out: dict[str, object] = {
        "median_s_per_note": round(statistics.median(seconds), 4),
        "mean_s_per_note": round(statistics.fmean(seconds), 4),
        "max_s_per_note": round(max(seconds), 4),
        "on_ac_power": sorted({str(m["machine"].get("on_ac_power")) for m in metas}),
        "llm_failures": sum(m.get("llm_failures", 0) for m in metas),
    }
    stage2 = [r["seconds_stage2"] for r in entry["notes"] if "seconds_stage2" in r]
    if stage2:
        out["median_s_stage2"] = round(statistics.median(stage2), 4)
    return out


# --------------------------------------------------------------------------- markdown


def _fmt(cell: dict, bound: bool = False) -> str:
    if cell["point"] is None:
        return "n/a"
    lo, hi = cell["ci"]
    mark = "≥" if bound else ""
    return f"{mark}{cell['point']:.3f} [{lo:.3f}, {hi:.3f}]"


def markdown(results: list[dict], n_boot: int, versions: list[str] | None = None) -> str:
    """Markdown summary; ``versions`` are the localscrub versions the runs recorded."""
    label = f"localscrub {', '.join(versions)}" if versions else "localscrub"
    lines = [
        f"# Benchmark statistics ({label})",
        "",
        "Generated by `scripts/bench_ci.py` from the `scripts/bench_spans.py` runs in this "
        "folder. Counts and rates only.",
        "",
        "**Method.** Point estimates are micro-averaged over all gold spans, with the "
        "definitions of `localscrub.evaluation` (redaction recall: every character of the "
        "gold span removed, any type; relaxed: type + overlap; strict: type + exact "
        "boundaries; one-to-one matching per note). Brackets are 95% percentile bootstrap "
        f"intervals, {n_boot:,} resamples, RNG seed {RNG_SEED}. The resampling unit is the "
        "note: spans are clustered within notes, so spans are never resampled on their own. "
        "Corpora pooled over generation seeds are resampled within each seed (stratified). "
        "Paired comparisons apply the same resampled notes to both systems. The exact "
        "McNemar test on span-level discordant pairs is a secondary statistic: it assumes "
        "independent spans, which does not hold (spans cluster within notes), so its "
        "p-values are optimistic. No correction for multiple comparisons.",
        "",
        "**MTSamples precision is a lower bound** (marked ≥): the gold marks only the "
        "injected identifiers, while the authentic transcription prose keeps unlabeled "
        "names, dates and places that count as false positives when a system finds them.",
        "",
    ]
    present = {s for res in results for s in res["systems"]}
    if present & {"openmed-native", "ner-openmed"}:
        lines += [
            "**OpenMed.** `ner-openmed` is localscrub's NER tier with the OpenMed "
            "PII-SuperClinical-Small-44M checkpoint (`localscrub eval --ner --ner-model ...`); "
            "`openmed-native` is the same checkpoint at the same Hub commit through "
            "OpenMed's own `deidentify()` with its default post-processing (released PyPI "
            "package; version and commit in each run's `.meta.json`). Its labels map to "
            "localscrub types as in `scripts/bench_spans.py` (`OPENMED_TO_LOCALSCRUB`); "
            "everything it masks counts toward redaction recall.",
            "",
            "**`openmed-native` masks text the gold does not annotate** (ages, genders, "
            "race, occupation, times, user names, ...). Those labels have no localscrub "
            "type, so, as for Presidio's unmapped types, they are left out of the typed "
            "metrics and do not enter the relaxed precision column; the over-masking "
            "table counts them. Counted as false positives, they would lower its "
            "precision further. The masked-span share outside any gold span is that "
            "precision-like figure (on MTSamples again a lower bound).",
            "",
            "**Fragments.** `openmed-native` returns a first and a last name, and the "
            "parts of an address, as separate spans and masks them one by one; the "
            "space or comma between two parts stays in the output. Under the "
            "every-character rule that gold span is not redacted, and with one-to-one "
            "matching the second part is a relaxed false positive. The fragment table "
            "shows the effect of both rules: redaction recall counting only letters and "
            "digits, and relaxed precision without false positives that overlap a gold "
            "span of their own type. It needs per-span fields that only the newer runs "
            "record, so it lists only those systems.",
            "",
        ]
    for res in results:
        group = res["group"]
        bound = group in LOWER_BOUND_PRECISION
        seeds = ", ".join(map(str, res["seeds"])) or "none (fixed test set)"
        lines += [
            f"## {GROUP_LABEL.get(group, group)}",
            "",
            f"{res['notes']} notes, {res['spans']} gold spans; seeds: {seeds}.",
            "",
            "| system | redaction recall | relaxed recall | relaxed precision | strict F1 "
            "| median s/note | LLM failures |",
            "|---|---|---|---|---|---|---|",
        ]
        for s in res["systems"]:
            row = res["pooled"][s]["ALL"]
            t = res["timing"][s]
            lines.append(
                f"| {s} | {_fmt(row['redaction_recall'])} | {_fmt(row['relaxed_recall'])} "
                f"| {_fmt(row['relaxed_precision'], bound)} | {_fmt(row['strict_f1'])} "
                f"| {t['median_s_per_note']:.3f} | {t['llm_failures']} |"
            )
        if res["paired"]:
            lines += [
                "",
                "Paired differences in redaction recall (a − b), same notes:",
                "",
                "| a − b | difference [95% CI] | spans only a / only b | exact McNemar p "
                "(spans, optimistic) | notes a better / b better |",
                "|---|---|---|---|---|",
            ]
            for p in res["paired"]:
                lo, hi = p["ci"]
                lines.append(
                    f"| {p['a']} − {p['b']} | {p['diff']:+.4f} [{lo:+.4f}, {hi:+.4f}] "
                    f"| {p['spans_only_a']} / {p['spans_only_b']} "
                    f"| {_p(p['mcnemar_exact_p'])} "
                    f"| {p['notes_a_better']} / {p['notes_b_better']} |"
                )
        if res.get("fragments"):
            fr = res["fragments"]
            lines += [
                "",
                "Fragment sensitivity (see the note at the top):",
                "",
                "| system | redaction recall | letters + digits removed | relaxed precision "
                "| without FPs on gold of their type | relaxed FPs (on gold) |",
                "|---|---|---|---|---|---|",
            ]
            for s, row in fr["systems"].items():
                lines.append(
                    f"| {s} | {_fmt(row['redaction_recall'])} "
                    f"| {_fmt(row['redaction_recall_alnum'])} "
                    f"| {_fmt(row['relaxed_precision'], bound)} "
                    f"| {_fmt(row['relaxed_precision_without_on_gold_fp'], bound)} "
                    f"| {row['fp_relaxed']} ({row['fp_relaxed_on_gold']}) |"
                )
            for p in fr["paired"]:
                lo, hi = p["ci"]
                lines.append(
                    f"| {p['a']} − {p['b']} (difference, letters + digits) "
                    f"| | {p['diff']:+.4f} [{lo:+.4f}, {hi:+.4f}] | | | |"
                )
        if res.get("overmasking"):
            lines += [
                "",
                "Masked spans that overlap no gold span (over-masking), and the labels with "
                "no localscrub type:",
                "",
                "| system | masked spans | outside any gold span | share | unmapped labels |",
                "|---|---|---|---|---|",
            ]
            for s, m in res["overmasking"].items():
                top = ", ".join(f"{k} {v}" for k, v in list(m["unmapped_by_label"].items())[:12])
                share = (
                    "n/a" if m["share_outside_gold"] is None else f"{m['share_outside_gold']:.3f}"
                )
                lines.append(
                    f"| {s} | {m['removed']} | {m['removed_outside_gold']} | {share} "
                    f"| {top or 'none'} |"
                )
        if "transcript_clustered" in res:
            tc = res["transcript_clustered"]
            lines += [
                "",
                f"Sensitivity: {tc['notes']} notes come from {tc['unique_transcripts']} distinct "
                "source transcripts (seeds can draw the same one). Resampling source "
                "transcripts instead of notes:",
                "",
                "| system | redaction recall, transcript-clustered CI |",
                "|---|---|",
            ]
            for s in res["systems"]:
                lines.append(f"| {s} | {_fmt(tc['redaction_recall'][s])} |")
            for p in tc["paired"]:
                lo, hi = p["ci"]
                lines.append(f"| {p['a']} − {p['b']} (difference) | [{lo:+.4f}, {hi:+.4f}] |")
        if res["per_seed"]:
            lines += [
                "",
                "Per seed (500 notes each):",
                "",
                "| seed | system | redaction recall | relaxed precision | strict F1 |",
                "|---|---|---|---|---|",
            ]
            for seed, per in res["per_seed"].items():
                for s in res["systems"]:
                    row = per[s]
                    lines.append(
                        f"| {seed} | {s} | {_fmt(row['redaction_recall'])} "
                        f"| {_fmt(row['relaxed_precision'], bound)} | {_fmt(row['strict_f1'])} |"
                    )
            lines += ["", "Spread of the per-seed point estimates (min – max, SD):", ""]
            lines += ["| system | redaction recall | relaxed precision | strict F1 |"]
            lines += ["|---|---|---|---|"]
            for s in res["systems"]:
                cells = []
                for m in ("redaction_recall", "relaxed_precision", "strict_f1"):
                    sp = res["seed_spread"][s][m]
                    if sp["min"] is None or sp["sd"] is None:
                        cells.append("n/a")
                    else:
                        cells.append(f"{sp['min']:.3f} – {sp['max']:.3f} (SD {sp['sd']:.4f})")
                lines.append(f"| {s} | " + " | ".join(cells) + " |")
        types = list(res["gold_by_type"])
        for metric, title in (
            ("redaction_recall", "Redaction recall"),
            ("relaxed_recall", "Relaxed recall"),
            ("relaxed_precision", "Relaxed precision"),
            ("strict_f1", "Strict F1"),
        ):
            lines += [
                "",
                f"{title} by entity type (pooled):",
                "",
                "| type | gold | " + " | ".join(res["systems"]) + " |",
                "|---|---|" + "---|" * len(res["systems"]),
            ]
            for t in types:
                cells = [
                    _fmt(res["pooled"][s][t][metric], bound and metric == "relaxed_precision")
                    for s in res["systems"]
                ]
                lines.append(f"| {t} | {res['gold_by_type'][t]} | " + " | ".join(cells) + " |")
        lines.append("")
    return "\n".join(lines)


def _p(p: float) -> str:
    if p == 0.0:
        return "< 1e-300"  # below the smallest double; exact value underflows
    return f"{p:.3g}" if p >= 1e-4 else f"{p:.1e}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("bench", type=Path, help="benchmark folder holding runs/")
    parser.add_argument("--n-boot", type=int, default=N_BOOT)
    parser.add_argument("--out", type=Path, default=None, help="default: <bench>/stats")
    args = parser.parse_args()

    found = load_runs(args.bench / "runs")
    if not found:
        raise SystemExit(f"no finished runs under {args.bench / 'runs'}")
    by_group: dict[str, dict[str, dict]] = defaultdict(dict)
    for (system, group), entry in found.items():
        by_group[group][system] = entry
    groups = [g for g in GROUP_ORDER if g in by_group] + sorted(
        g for g in by_group if g not in GROUP_ORDER
    )
    results = []
    for group in groups:
        print(f"bootstrapping {group}: {', '.join(sorted(by_group[group]))}", flush=True)
        results.append(analyze_group(group, by_group[group], args.n_boot))

    out = args.out or args.bench / "stats"
    out.mkdir(parents=True, exist_ok=True)
    payload = {
        "method": {
            "n_boot": args.n_boot,
            "rng_seed": RNG_SEED,
            "level": LEVEL,
            "interval": "percentile",
            "resampling_unit": "note (stratified by generation seed when pooled)",
            "paired": "same resampled notes for both systems; exact McNemar on span "
            "discordant pairs as a secondary statistic (spans cluster within notes)",
        },
        "groups": results,
    }
    lf = "\n"
    (out / "stats.json").write_text(json.dumps(payload, indent=2), encoding="utf-8", newline=lf)
    versions = sorted(
        {
            m["localscrub_version"]
            for e in found.values()
            for m in e["meta"]
            if m.get("localscrub_version")
        }
    )
    (out / "summary.md").write_text(
        markdown(results, args.n_boot, versions), encoding="utf-8", newline=lf
    )
    print(f"wrote {out / 'stats.json'} and {out / 'summary.md'}")


if __name__ == "__main__":
    main()
