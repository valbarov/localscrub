"""Synthetic Hospital injection benchmark (experimental second injection corpus).

Synthetic Hospital (Park, Chen and Dettmers, arXiv:2609.30027; MIT license)
is a fully synthetic longitudinal EHR corpus: 1,268 patients, 5,602 encounter
notes in a sectioned EHR layout. It carries no PHI labels and almost no
identifiers, so it is used here the same way as MTSamples: fully synthetic
identifiers are injected at known offsets (``corpus.mtsamples.inject``).

Differences from the MTSamples benchmark:

- The prose is EHR-style (section headers, problem lists, lab tables), not
  dictation.
- Every note starts with ``Date:`` and ``Provider:`` lines whose values are
  also record fields, so those two identifiers are exact *native* gold
  spans. Injections never land inside that header block.
- Other native dates in the body ("diagnosed 2020-01-15") are not in the
  gold, so precision is a lower bound, as with MTSamples.
- Notes of one patient share text (history, medications); the note is not
  an independent sampling unit across encounters of the same patient.

Data handling: ``patient_profiles.jsonl`` is downloaded from the upstream
repository at a pinned commit into ``data/synthhospital/`` and verified by
SHA-256. The benchmark is a pure function of ``(jsonl, count, seed,
injections)``.
"""

from __future__ import annotations

import json
import random
from dataclasses import dataclass
from pathlib import Path

from localscrub.corpus.generator import GoldSpan, SyntheticNote
from localscrub.corpus.mtsamples import fetch as _fetch
from localscrub.corpus.mtsamples import inject
from localscrub.corpus.values import Fabricator
from localscrub.entities import EntityType

SYNTHHOSPITAL_COMMIT = "911f34c4ac65a508543c4b3b90c373a0cd16534d"
SYNTHHOSPITAL_URL = (
    "https://raw.githubusercontent.com/sparkcpark/synthetic_hospital/"
    f"{SYNTHHOSPITAL_COMMIT}/patient_profiles.jsonl"
)
SYNTHHOSPITAL_SHA256 = "9c7a17296273ead0d212e27abbd45dd3000cf02f4404012a26420d29751a2a30"
DEFAULT_PATH = Path("data/synthhospital/patient_profiles.jsonl")

_TITLE_PREFIX = "Dr. "


@dataclass(frozen=True, slots=True)
class Encounter:
    """One encounter note with the native identifiers its header carries."""

    encounter_id: int
    patient_id: int
    text: str
    #: identifiers of the header block, exact offsets into ``text``
    native_spans: tuple[GoldSpan, ...]
    #: offset of the first character after the header block
    body_start: int


def fetch(dest: Path = DEFAULT_PATH) -> Path:
    """Download the pinned JSONL if absent; verify the checksum either way."""
    return _fetch(dest, url=SYNTHHOSPITAL_URL, expected_sha256=SYNTHHOSPITAL_SHA256)


def _native_spans(text: str, body_start: int, date: str, attending: str) -> tuple[GoldSpan, ...]:
    """Gold spans for the header ``Date:`` and ``Provider:`` values.

    Only an exact match of the record field on its own header line counts; a
    note whose header does not carry the field verbatim gets no native span
    for it (the gold must stay exact, never guessed).
    """
    spans: list[GoldSpan] = []
    name = attending.removeprefix(_TITLE_PREFIX)
    for label, value, entity_type in (
        ("Date: ", date, EntityType.DATE),
        ("Provider: " + _TITLE_PREFIX, name, EntityType.NAME),
    ):
        if not value:
            continue
        start = text.find("\n" + label + value, 0, body_start)
        if start < 0:
            continue
        start += 1 + len(label)
        spans.append(GoldSpan(entity_type, start, start + len(value), value))
    return tuple(spans)


def load_encounters(
    jsonl_path: Path, *, min_chars: int = 500, max_chars: int = 3500
) -> list[Encounter]:
    """Encounter notes within the length band, in stable file order."""
    encounters: list[Encounter] = []
    with jsonl_path.open(encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            patient = json.loads(line)
            for record in patient["encounters"]:
                text = (record.get("note_text") or "").strip()
                if not min_chars <= len(text) <= max_chars:
                    continue
                # the header block ends at the first blank line
                blank = text.find("\n\n")
                body_start = blank + 2 if blank >= 0 else 0
                encounters.append(
                    Encounter(
                        encounter_id=int(record["encounter_id"]),
                        patient_id=int(patient["patient_id"]),
                        text=text,
                        native_spans=_native_spans(
                            text,
                            body_start,
                            str(record.get("encounter_date") or ""),
                            str(record.get("attending_name") or ""),
                        ),
                        body_start=body_start,
                    )
                )
    return encounters


def build_benchmark(
    jsonl_path: Path = DEFAULT_PATH,
    count: int = 100,
    seed: int = 0,
    injections: int = 4,
    *,
    min_chars: int = 500,
    max_chars: int = 3500,
) -> list[SyntheticNote]:
    """Inject synthetic PHI into ``count`` encounter notes, deterministically."""
    pool = load_encounters(jsonl_path, min_chars=min_chars, max_chars=max_chars)
    if count > len(pool):
        raise ValueError(f"asked for {count} notes but only {len(pool)} encounters qualify")
    rng = random.Random(seed)
    fab = Fabricator(rng)
    notes: list[SyntheticNote] = []
    for i, pool_index in enumerate(sorted(rng.sample(range(len(pool)), count))):
        encounter = pool[pool_index]
        text, gold = inject(
            encounter.text,
            fab,
            injections,
            body_start=encounter.body_start,
            base_spans=encounter.native_spans,
        )
        notes.append(
            SyntheticNote(id=f"sh-{i:05d}", note_type="synthhospital", text=text, spans=gold)
        )
    return notes
