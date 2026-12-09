"""Unit tests for the scoring helpers in scripts/bench_spans.py.

Synthetic strings only; no model is loaded (the OpenMed system itself needs
the released package in an overlay and runs only in the benchmark).
"""

import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from localscrub.corpus import GoldSpan, SyntheticNote
from localscrub.entities import EntityType
from localscrub.evaluation import NotePrediction, score

_PATH = Path(__file__).resolve().parents[1] / "scripts" / "bench_spans.py"
_spec = importlib.util.spec_from_file_location("bench_spans", _PATH)
bench_spans = importlib.util.module_from_spec(_spec)
sys.modules["bench_spans"] = bench_spans
_spec.loader.exec_module(bench_spans)

TEXT = "Seen: Imani Underhill on 03/14/2024. Age 64."
NAME = GoldSpan(EntityType.NAME, 6, 21, "Imani Underhill")
DATE = GoldSpan(EntityType.DATE, 25, 35, "03/14/2024")
NOTE = SyntheticNote(id="n0", note_type="t", text=TEXT, spans=(NAME, DATE))


def _entity(label, start, end, mask):
    return SimpleNamespace(label=label, start=start, end=end, redacted_text=mask)


# first and last name masked in two parts, the date whole, plus an age
ENTITIES = [
    _entity("first_name", 6, 11, "[FIRST_NAME]"),
    _entity("last_name", 12, 21, "[LAST_NAME]"),
    _entity("date", 25, 35, "[DATE]"),
    _entity("age", 41, 43, "[AGE]"),
]
MASKED = "Seen: [FIRST_NAME] [LAST_NAME] on [DATE]. Age [AGE]."


def test_rebuild_masked_reproduces_the_output():
    assert bench_spans.rebuild_masked(TEXT, ENTITIES) == MASKED
    overlapping = [_entity("a", 0, 5, "[A]"), _entity("b", 3, 8, "[B]")]
    assert bench_spans.rebuild_masked(TEXT, overlapping) is None


def test_alnum_covered_forgives_only_non_alphanumeric_gaps():
    parts = [(6, 11), (12, 21)]
    assert not bench_spans.alnum_covered(TEXT, 6, 21, [(6, 11)])
    assert bench_spans.alnum_covered(TEXT, 6, 21, parts)
    assert bench_spans.alnum_covered(TEXT, 25, 35, [(25, 27), (28, 30), (31, 35)])


def test_match_note_fragments_and_overmasking():
    pred = NotePrediction(
        spans=((EntityType.NAME, 6, 11), (EntityType.NAME, 12, 21), (EntityType.DATE, 25, 35)),
        removed=tuple((e.start, e.end) for e in ENTITIES),
    )
    out = bench_spans.match_note(NOTE, pred)
    assert out["redacted"] == [False, True]  # the space at 11 is not removed
    assert out["redacted_alnum"] == [True, True]
    assert out["relaxed"] == {0, 1}
    assert out["fp"][False][EntityType.NAME] == 1  # the second name part
    assert out["fp_relaxed_on_gold"] == 1
    assert out["removed_outside_gold"] == 1  # the age
    # the per-span records still re-aggregate to evaluation.score
    report = score([NOTE], [pred])
    assert report.redaction_recall == 0.5


def test_openmed_map_targets_are_localscrub_types():
    assert all(isinstance(v, EntityType) for v in bench_spans.OPENMED_TO_LOCALSCRUB.values())
    for label in ("age", "gender", "race_ethnicity", "occupation", "time", "user_name"):
        assert label not in bench_spans.OPENMED_TO_LOCALSCRUB
    from localscrub.recognizers.ner import OPENMED_LABEL_MAP

    # name and address parts as in the NER tier's map for the same checkpoint
    for label, etype in OPENMED_LABEL_MAP.items():
        assert bench_spans.OPENMED_TO_LOCALSCRUB[label] is etype


def _native(entities, output):
    """An OpenMedNativeSystem with a fake deidentify(); no package or model needed."""
    system = object.__new__(bench_spans.OpenMedNativeSystem)
    system.model = "m"
    system.loader = None
    system.mapping = bench_spans.OPENMED_TO_LOCALSCRUB
    system.deidentify = lambda text, **_: SimpleNamespace(
        pii_entities=entities, deidentified_text=output
    )
    return system


def test_native_predict_uses_entity_intervals_and_maps_labels():
    pred, extra = _native(ENTITIES, MASKED).predict(0, TEXT)
    assert pred.removed == tuple((e.start, e.end) for e in ENTITIES)
    assert [t for t, _, _ in pred.spans] == [EntityType.NAME, EntityType.NAME, EntityType.DATE]
    assert extra["openmed_unmapped"] == {"age": 1}
    assert extra["openmed_rebuild_mismatch"] is False
    assert extra["openmed_trailing_ws_trimmed"] == 0


def test_native_predict_accepts_the_trimmed_final_newline():
    pred, extra = _native(ENTITIES, MASKED).predict(0, TEXT + "\n")
    assert extra["openmed_rebuild_mismatch"] is False
    assert extra["openmed_trailing_ws_trimmed"] == 1
    assert pred.removed[-1] == (len(TEXT), len(TEXT) + 1)


def test_native_predict_stops_on_any_other_difference():
    with pytest.raises(SystemExit):
        _native(ENTITIES, MASKED.replace("Seen", "Seen again")).predict(0, TEXT)
