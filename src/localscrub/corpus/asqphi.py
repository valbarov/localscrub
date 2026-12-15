"""ASQ-PHI query benchmark (experimental third-party corpus, no injection).

ASQ-PHI (Weatherhead, Golovko and McCaffrey, Data in Brief 65 (2026) 112586,
doi:10.1016/j.dib.2026.112586; MIT license) is a fully synthetic set of
1,051 short clinical search queries written by GPT-4o: 832 carry one to five
HIPAA identifiers (2,973 in total, 13 types) and 219 are *hard negatives*
that look similar and carry none.

Differences from the injection benchmarks:

- Nothing is injected. The identifiers and their labels come from the
  dataset, so this is third-party gold, not gold by construction. The
  authors report a clinician audit of 300 records.
- The text is one-line queries (72 to 215 characters), not notes.
- The dataset gives each identifier as ``identifier_type`` plus the exact
  string, with no offsets. :func:`locate` turns the strings into spans; a
  value that cannot be located raises, so the gold is never guessed.
- ``GEOGRAPHIC_LOCATION`` covers hospital and clinic names ("Mt. Sinai",
  "Elm Clinic") next to cities and addresses. It maps to
  ``GEO_SUBDIVISION``.
- Hard negatives have no gold spans; any redaction in one is over-redaction.
  They keep the note type ``asqphi-negative`` so a harness can split them.

Data handling: ``synthetic_clinical_queries.txt`` is downloaded from the
upstream repository at a pinned commit into ``data/asqphi/`` and verified by
SHA-256. The benchmark is a pure function of that file.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from localscrub.corpus.generator import GoldSpan, SyntheticNote
from localscrub.corpus.mtsamples import fetch as _fetch
from localscrub.entities import EntityType

ASQPHI_COMMIT = "d8dec91a3bc127f7b438384b897a036501cca765"
ASQPHI_URL = (
    "https://raw.githubusercontent.com/JamesWeatherhead/asq-phi/"
    f"{ASQPHI_COMMIT}/data/synthetic_clinical_queries.txt"
)
ASQPHI_SHA256 = "cf00e424b8d2347d019f9f34e2ad1510cb4d853605410f8314bef44df8021fc8"
DEFAULT_PATH = Path("data/asqphi/synthetic_clinical_queries.txt")

NOTE_TYPE_POSITIVE = "asqphi"
NOTE_TYPE_NEGATIVE = "asqphi-negative"

_QUERY_DELIM = "===QUERY==="
_TAGS_DELIM = "===PHI_TAGS==="

#: ASQ-PHI identifier types -> localscrub entity types.
ASQPHI_TO_LOCALSCRUB: dict[str, EntityType] = {
    "NAME": EntityType.NAME,
    "GEOGRAPHIC_LOCATION": EntityType.GEO_SUBDIVISION,
    "DATE": EntityType.DATE,
    "MEDICAL_RECORD_NUMBER": EntityType.MRN,
    "HEALTH_PLAN_BENEFICIARY_NUMBER": EntityType.HEALTH_PLAN_ID,
    "PHONE_NUMBER": EntityType.PHONE,
    "SOCIAL_SECURITY_NUMBER": EntityType.SSN,
    "EMAIL_ADDRESS": EntityType.EMAIL,
    "UNIQUE_IDENTIFIER": EntityType.OTHER_UNIQUE_ID,
    "ACCOUNT_NUMBER": EntityType.ACCOUNT_NUMBER,
    "FAX_NUMBER": EntityType.FAX,
    "CERTIFICATE_LICENSE_NUMBER": EntityType.LICENSE_NUMBER,
    "IP_ADDRESS": EntityType.IP_ADDRESS,
}

# Typographic quotes folded for matching only: one upstream value is written
# with a straight apostrophe where its query has a curly one. Each character
# maps to one character, so offsets are unchanged.
_QUOTE_FOLD = str.maketrans({"‘": "'", "’": "'", "“": '"', "”": '"'})


@dataclass(frozen=True, slots=True)
class Query:
    """One ASQ-PHI record: the query and its identifiers as (type, value)."""

    text: str
    tags: tuple[tuple[str, str], ...]


def fetch(dest: Path = DEFAULT_PATH) -> Path:
    """Download the pinned dataset file if absent; verify the checksum either way."""
    return _fetch(dest, url=ASQPHI_URL, expected_sha256=ASQPHI_SHA256)


def load_queries(path: Path) -> list[Query]:
    """Parse the delimiter format, in file order. A malformed block raises."""
    raw = path.read_text(encoding="utf-8").replace("\r\n", "\n")
    queries: list[Query] = []
    for index, block in enumerate(raw.split(_QUERY_DELIM)[1:]):
        query_part, delim, tags_part = block.partition(_TAGS_DELIM)
        text = query_part.strip()
        if not delim or not text or "\n" in text:
            raise ValueError(f"{path}: record {index} is not one query line plus {_TAGS_DELIM}")
        tags: list[tuple[str, str]] = []
        for line in tags_part.splitlines():
            line = line.strip()
            if not line:
                continue
            tag = json.loads(line)
            if not isinstance(tag, dict):
                raise ValueError(f"{path}: record {index} has a tag that is not an object")
            kind, value = tag.get("identifier_type"), tag.get("value")
            if not isinstance(kind, str) or not isinstance(value, str) or not value:
                raise ValueError(f"{path}: record {index} has a tag without a type or a value")
            tags.append((kind, value))
        queries.append(Query(text=text, tags=tuple(tags)))
    return queries


def locate(query: Query) -> tuple[GoldSpan, ...]:
    """Exact gold spans for the identifiers of one query, in text order.

    Each tag takes the first occurrence of its value that no other tag has
    taken. Longer values go first, so a value that is also part of a longer
    one (hospital ``UCSF`` and record number ``UCSF-12345``) lands on its own
    occurrence. An unknown type or a value that is not in the query raises.
    """
    folded = query.text.translate(_QUOTE_FOLD)
    taken: list[tuple[int, int]] = []
    spans: list[GoldSpan] = []
    for kind, value in sorted(query.tags, key=lambda tag: -len(tag[1])):
        if kind not in ASQPHI_TO_LOCALSCRUB:
            raise ValueError(f"unknown ASQ-PHI identifier type {kind!r}")
        needle = value.translate(_QUOTE_FOLD)
        start = folded.find(needle)
        while start >= 0 and any(start < b and a < start + len(needle) for a, b in taken):
            start = folded.find(needle, start + 1)
        if start < 0:
            raise ValueError(f"identifier {value!r} ({kind}) is not in its query")
        end = start + len(needle)
        taken.append((start, end))
        spans.append(GoldSpan(ASQPHI_TO_LOCALSCRUB[kind], start, end, query.text[start:end]))
    return tuple(sorted(spans, key=lambda span: span.start))


def build_benchmark(path: Path = DEFAULT_PATH) -> list[SyntheticNote]:
    """Every ASQ-PHI query as a note with exact gold spans, in file order."""
    notes: list[SyntheticNote] = []
    for index, query in enumerate(load_queries(path)):
        spans = locate(query)
        notes.append(
            SyntheticNote(
                id=f"asq-{index:05d}",
                note_type=NOTE_TYPE_POSITIVE if spans else NOTE_TYPE_NEGATIVE,
                text=query.text,
                spans=spans,
            )
        )
    return notes
