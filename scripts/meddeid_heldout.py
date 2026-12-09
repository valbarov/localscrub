r"""Rebuild the held-out MedDeID sample of 2026-12-09 from the public release.

The sample is 500 en-US notes of the MedDeID English synthetic *corpus*
release (CC BY 4.0), a different release from the test split, never used in
localscrub development. Its note ids are in ``docs/data/meddeid-heldout-500-ids.txt``;
``docs/data/meddeid-excluded-200-ids.txt`` lists the 200-note subset left out
before the draw, because it may have been looked at.

1. Download ``data/train.jsonl`` of
   https://huggingface.co/datasets/stighellemans/meddeid-english-synthetic-corpus
2. Convert the en-US notes::

       uv run python scripts/convert_meddeid.py \
           <release>/data/train.jsonl <B>/source/meddeid-corpus-en-US.jsonl --locale en-US

3. Rebuild the sample (checks every checksum and redoes the seeded draw)::

       uv run python scripts/meddeid_heldout.py \
           <release>/data/train.jsonl <B>/source/meddeid-corpus-en-US.jsonl \
           <B>/corpora/meddeid-heldout-500.jsonl

Then score ``<B>`` as in docs/results.md, "How to reproduce". Prints counts
and checksums only, never note text.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path

SEED = 20261209
N = 500
SOURCE_SHA256 = "e86427e0a2a0ef54ab4f55bb500ef6e99d58f04bb2cd8ff1c9bd0565f458ef38"
CONVERTED_SHA256 = "44126684b6f243eb88da4168b1d3c424d3cd073fc5ede8ed83030acfe9ee37df"
SAMPLE_SHA256 = "f8602de17dd6cf4bf56d86e129d8f0912f5cee87d759fe843200c8138d91b7f1"
DATA = Path(__file__).resolve().parent.parent / "docs" / "data"
IDS = DATA / "meddeid-heldout-500-ids.txt"
EXCLUDED = DATA / "meddeid-excluded-200-ids.txt"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_ids(path: Path) -> list[str]:
    return [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def draw(pool_ids: list[str], excluded: set[str]) -> set[str]:
    """The seeded draw: ``N`` ids from the sorted pool minus the excluded ids."""
    eligible = sorted(i for i in pool_ids if i not in excluded)
    return set(random.Random(SEED).sample(eligible, N))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("source", type=Path, help="the release's data/train.jsonl")
    parser.add_argument("converted", type=Path, help="convert_meddeid.py --locale en-US output")
    parser.add_argument("out", type=Path, help="sample corpus to write (JSONL)")
    args = parser.parse_args()

    if sha256(args.source) != SOURCE_SHA256:
        raise SystemExit("source checksum mismatch: not the 2026-12-09 MedDeID corpus release")
    if sha256(args.converted) != CONVERTED_SHA256:
        raise SystemExit("converted file differs from the one sampled on 2026-12-09")
    lines = [line for line in args.converted.read_text(encoding="utf-8").splitlines() if line]
    pool = [json.loads(line)["id"] for line in lines]
    ids = set(read_ids(IDS))
    excluded = set(read_ids(EXCLUDED))
    if draw(pool, excluded) != ids or len(ids) != N:
        raise SystemExit("the seeded draw does not reproduce the published id list")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    kept = [line for line, i in zip(lines, pool, strict=True) if i in ids]  # source order
    with args.out.open("w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(kept) + "\n")
    ok = sha256(args.out) == SAMPLE_SHA256
    print(f"{len(kept)} notes written to {args.out}; checksum {'matches' if ok else 'DIFFERS'}")
    if not ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
