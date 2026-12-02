"""Convert the MedDeID English synthetic benchmark to the localscrub eval format.

Source: https://huggingface.co/datasets/stighellemans/meddeid-english-synthetic-benchmark
(CC BY 4.0, `data/test.jsonl`). Pin the download to a commit and check it
against the repo's CHECKSUMS.sha256 before converting.

    python scripts/convert_meddeid.py data/benchmarks/meddeid-benchmark/test.jsonl \
        data/corpora/meddeid-300.jsonl

Label mapping (MedDeID -> localscrub EntityType), and why:

- Name:*                      -> NAME
- Organization:*              -> NAME   (same policy as the NER extra, which
                                         maps i2b2 HOSP / PATORG to NAME)
- Address_Location:*          -> GEO_SUBDIVISION
- Date                        -> DATE
- Age_Birthdate               -> DATE for birth dates and ages > 89;
                                 ages <= 89 are DROPPED (not PHI under
                                 45 CFR 164.514(b)(2), and localscrub
                                 deliberately leaves them in)
- Contactdetails              -> EMAIL if it contains '@', URL if it looks
                                 like one, else PHONE
- ID:Patient                  -> SSN if US-SSN shaped (dashed, spaced or bare
                                 9 digits flagged as a national identifier),
                                 NATIONAL_ID for other national identifiers,
                                 OTHER_UNIQUE_ID if the text just before it
                                 says "accession", else MRN
- ID:Caregiver                -> LICENSE_NUMBER
- Profession                  -> DROPPED (not a HIPAA identifier)

`--strip-titles` trims a leading title ("Dr ") and trailing credentials
(", MD", ", MBBS") from name spans. MedDeID annotates them as part of the
name; localscrub follows the i2b2 convention, where they are not. Neither
is identifying, so with this flag a name counts as redacted when the name
itself is. Report which setting a number was measured with.

MedDeID's ID labels are coarser than ours, so the typed ID rows are
approximate; redaction recall is type-agnostic and unaffected.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

_SSN = re.compile(r"^\d{3}-\d{2}-\d{4}$")
_SSN_LOOSE = re.compile(r"^\d{3}[- ]?\d{2}[- ]?\d{4}$")
_TITLE = re.compile(r"^(?:Dr|Mr|Mrs|Ms|Miss|Prof)\.?\s+", re.IGNORECASE)
_CREDENTIALS = re.compile(
    r"(?:,\s*(?:MD|DO|MBBS|MBChB|RN|NP|PA|PA-C|PhD|DNP|FRCP|FRCS|MRCP|MRCGP))+$", re.IGNORECASE
)
_URL = re.compile(r"^(https?://|www\.)", re.IGNORECASE)
_YEAR = re.compile(r"\b(18|19|20)\d{2}\b")
_AGE_YEARS = re.compile(r"^(\d{1,3})\s*-?\s*(y/?o|years?|yrs?)?$", re.IGNORECASE)


def _age_birthdate(text: str) -> str | None:
    """DATE for a birth date or an age over 89; None for any other age."""
    stripped = text.strip()
    if _YEAR.search(stripped):
        return "DATE"  # a birth date
    match = _AGE_YEARS.match(stripped)
    if match and int(match.group(1)) > 89:
        return "DATE"  # ages over 89 are PHI
    return None  # an age in years <= 89, or in months / weeks / days


def map_label(span: dict[str, object], before: str = "") -> str | None:
    label = str(span["label"])
    text = str(span["text"])
    head = label.split(":", 1)[0]
    if head in ("Name", "Organization"):
        return "NAME"
    if head == "Address_Location":
        return "GEO_SUBDIVISION"
    if label == "Date":
        return "DATE"
    if label == "Age_Birthdate":
        return _age_birthdate(text)
    if label == "Contactdetails":
        if "@" in text:
            return "EMAIL"
        return "URL" if _URL.match(text) else "PHONE"
    if label == "ID:Patient":
        if _SSN.match(text):
            return "SSN"
        if str(span.get("semantic_type") or "").endswith(".national"):
            return "SSN" if _SSN_LOOSE.match(text) else "NATIONAL_ID"
        return "OTHER_UNIQUE_ID" if "accession" in before.lower() else "MRN"
    if label == "ID:Caregiver":
        return "LICENSE_NUMBER"
    if label == "Profession":
        return None
    raise ValueError(f"unmapped MedDeID label: {label!r}")


def main(
    src: Path, dst: Path, locale: str | None = None, strip_titles: bool = False
) -> None:
    kept: Counter[str] = Counter()
    dropped: Counter[str] = Counter()
    dst.parent.mkdir(parents=True, exist_ok=True)
    with src.open(encoding="utf-8") as fin, dst.open("w", encoding="utf-8", newline="\n") as fout:
        for line in fin:
            if not line.strip():
                continue
            row = json.loads(line)
            text = row["text"]
            meta = row.get("metadata_json")
            if isinstance(meta, str):
                meta = json.loads(meta)
            if locale is not None and (meta or {}).get("lang") != locale:
                continue
            entities = []
            for span in sorted(row["spans"], key=lambda s: s["begin"]):
                begin, end = int(span["begin"]), int(span["end"])
                if text[begin:end] != span["text"]:
                    raise ValueError(f"{row['document_id']}: offset mismatch at {begin}:{end}")
                mapped = map_label(span, text[max(0, begin - 40) : begin])
                if mapped is None:
                    dropped[str(span["label"])] += 1
                    continue
                if strip_titles and str(span["label"]).startswith("Name:"):
                    name = text[begin:end]
                    begin += len(name) - len(_TITLE.sub("", name))
                    end -= len(text[begin:end]) - len(_CREDENTIALS.sub("", text[begin:end]))
                kept[mapped] += 1
                entities.append(
                    {"type": mapped, "start": begin, "end": end, "text": text[begin:end]}
                )
            note = {
                "id": row["document_id"],
                "note_type": (meta or {}).get("document_type", "meddeid"),
                "text": text,
                "entities": entities,
            }
            fout.write(json.dumps(note, ensure_ascii=False) + "\n")
    print(f"wrote {dst}: {sum(kept.values())} gold spans kept", file=sys.stderr)
    for name, count in kept.most_common():
        print(f"  {count:5d} {name}", file=sys.stderr)
    print(f"dropped {sum(dropped.values())}: {dict(dropped)}", file=sys.stderr)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Convert a MedDeID JSONL file to the localscrub eval format."
    )
    parser.add_argument("src", type=Path, help="MedDeID data/test.jsonl or data/train.jsonl")
    parser.add_argument("dst", type=Path, help="output corpus for `localscrub eval`")
    parser.add_argument("--locale", choices=("en-US", "en-GB"), help="keep one locale only")
    parser.add_argument(
        "--strip-titles",
        action="store_true",
        help="trim titles and credentials from name spans (i2b2 convention)",
    )
    args = parser.parse_args()
    main(args.src, args.dst, args.locale, args.strip_titles)
