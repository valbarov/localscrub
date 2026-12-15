"""Date and age recognizers.

HIPAA Safe Harbor (45 CFR 164.514(b)(2)(i)(C)) covers all date elements more
specific than a year, plus ages over 89. Bare years are therefore excluded by
design; month and day without a year, and month with a year, are in scope.

Partial dates are the ambiguous ones, so they sit lower on the confidence
scale: ``March 15`` (0.70) and ``March 2024`` (0.80) need a capital letter
for that (``may 2024`` could be the verb), ``03/2024`` is 0.60, and a bare
``3/15`` is noise-floor unless a date word directly before it (``on``,
``since``, ``DOB:``) makes it a date. Blood-pressure-style fractions
(``120/80``), doses (``5/325``) and scores (``5/5 strength``) never get there:
the components must be a real month and day, and a unit or ``of`` after the
fraction rejects it.
"""

from __future__ import annotations

import bisect
import re
from datetime import date
from typing import ClassVar

from localscrub.entities import Entity, EntityType
from localscrub.recognizers.base import Pattern, RegexRecognizer

_MONTH = (
    r"(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?"
    r"|Aug(?:ust)?|Sep(?:t(?:ember)?)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)"
)
_MONTH_NUMBER = {
    name: number
    for number, name in enumerate(
        ("jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"),
        start=1,
    )
}
_YEAR = r"(?:19|20)\d{2}"
#: a year after a month name: four digits, or two after an apostrophe (Mar 15, '24)
_NAMED_YEAR = r"\d{4}|['\u2019]\d{2}"

#: a word right before a bare ``3/15`` that makes it a date rather than a fraction
#: (``from 3/15 to 3/20``: the range end shares the lead)
_DATE_LEAD = re.compile(
    r"\b(?:on|since|from|until|till|through|thru|dated?|as of|dob|born|admitted|admission"
    r"|discharged?|seen|visit(?:ed)?|returned|scheduled|starting|effective)[ \t]*:?[ \t]*"
    r"(?:\d{1,2}/\d{1,2}[ \t]*(?:-|to|through|thru|and)[ \t]*)?$",
    re.IGNORECASE,
)
#: a word right after a bare ``1/2`` that makes it a quantity or a score
_FRACTION_TAIL = re.compile(
    r"[ \t]*(?:tabs?|tablets?|caps?|capsules?|pills?|doses?|units?|strength|ns|of|times)\b",
    re.IGNORECASE,
)


def _is_month_day(month: int, day: int) -> bool:
    try:
        date(2000, month, day)  # a leap year, so Feb 29 is a real day
    except ValueError:
        return False
    return True


class DateRecognizer(RegexRecognizer):
    """Full dates at 0.90 (ambiguous numeric ones at 0.70); partial dates lower.

    ``01/02/03``-style dates are calendar-checked under both MDY and DMY
    readings; they stay in the escalation band because the reading itself is
    ambiguous.
    """

    name: ClassVar[str] = "date"
    entity_type: ClassVar[EntityType] = EntityType.DATE
    patterns: ClassVar[tuple[Pattern, ...]] = (
        # 2024-03-15
        Pattern(
            re.compile(r"(?<!\d)(?P<y>\d{4})-(?P<m>\d{2})-(?P<d>\d{2})(?!\d)"),
            confidence=0.90,
        ),
        # 2024/03/15, 2024.3.15 — year first, so not ambiguous
        Pattern(
            re.compile(
                rf"(?<![\d/.-])(?P<y>{_YEAR})(?P<sep>[/.])(?P<m>\d{{1,2}})(?P=sep)(?P<d>\d{{1,2}})"
                r"(?!\d|[/.-]\d)"
            ),
            confidence=0.90,
        ),
        # March 15, 2024 / Mar. 15 2024 / Mar 15th '24; without a year (March 15,
        # Mar 15th) see validate
        Pattern(
            re.compile(
                rf"\b(?P<mname>{_MONTH})\.?\s+(?P<day>\d{{1,2}})(?:st|nd|rd|th)?"
                rf"(?:,?\s+(?P<year>{_NAMED_YEAR}))?\b",
                re.IGNORECASE,
            ),
            confidence=0.90,
        ),
        # 15 March 2024 / 15 Mar. 2024 / 15th March 2024 / 15th of March '24;
        # without a year (15 March) see validate
        Pattern(
            re.compile(
                r"\b(?P<day>\d{1,2})(?:(?:st|nd|rd|th)(?:\s+of)?)?"
                rf"\s+(?P<mname>{_MONTH})\b\.?(?:,?\s+(?P<year>{_NAMED_YEAR})\b)?",
                re.IGNORECASE,
            ),
            confidence=0.90,
        ),
        # 15-Mar-2024, 15/Mar/24
        Pattern(
            re.compile(
                rf"\b(?P<day>\d{{1,2}})(?P<sep>[-/])(?P<mname>{_MONTH})(?P=sep)"
                r"(?P<year>\d{4}|\d{2})(?![\w-]|/\d)",
                re.IGNORECASE,
            ),
            confidence=0.90,
        ),
        # March 2024 / Mar. 2024 / March, 2024 / Mar '24 (lowercase "may 2024" is escalated)
        Pattern(
            re.compile(
                rf"\b(?P<mname>{_MONTH})\.?,?\s+(?P<year>{_YEAR}|['\u2019]\d{{2}})\b",
                re.IGNORECASE,
            ),
            confidence=0.80,
        ),
        # 3/15/2024, 15-3-24 — ambiguous ordering
        Pattern(
            re.compile(r"(?<![\d/-])(?P<a>\d{1,2})[/-](?P<b>\d{1,2})[/-](?P<yy>\d{2,4})(?![\d/-])"),
            confidence=0.70,
        ),
        # 03.15.1950 — dots only with a four-digit year (3.10.12 is a version)
        Pattern(
            re.compile(
                rf"(?<![\d.])(?P<a>\d{{1,2}})\.(?P<b>\d{{1,2}})\.(?P<yy>{_YEAR})(?!\d|\.\d)"
            ),
            confidence=0.70,
        ),
        # 03/2024 — month and year
        Pattern(
            re.compile(rf"(?<![\d/.-])(?P<mm>0?[1-9]|1[0-2])/(?P<yyyy>{_YEAR})(?![\d/]|[.-]\d)"),
            confidence=0.60,
        ),
        # 3/15 — month and day; noise-floor unless a date word leads (see validate)
        Pattern(
            re.compile(r"(?<![\d/])(?P<md_a>\d{1,2})/(?P<md_b>\d{1,2})(?![\d/]|[.,]\d)"),
            confidence=0.10,
        ),
    )
    context_words: ClassVar[frozenset[str]] = frozenset(
        {"dob", "born", "birth", "admitted", "discharged", "seen on", "visit"}
    )

    def validate(self, match: re.Match[str]) -> float | None:
        groups = match.groupdict()
        if groups.get("y"):
            if groups.get("sep") == "." and len(groups["m"] + groups["d"]) != 4:
                return None  # 2023.1.2 is a version; a dotted date is 2024.03.15
            try:
                date(int(groups["y"]), int(groups["m"]), int(groups["d"]))
            except ValueError:
                return None
            return 0.0
        if groups.get("yy"):
            a, b = int(groups["a"]), int(groups["b"])
            mdy = 1 <= a <= 12 and 1 <= b <= 31
            dmy = 1 <= b <= 12 and 1 <= a <= 31
            return 0.0 if mdy or dmy else None
        if groups.get("md_a"):
            return self._numeric_month_day(match)
        if groups.get("mname"):
            return self._month_name(match)
        return 0.0

    @staticmethod
    def _month_name(match: re.Match[str]) -> float | None:
        groups = match.groupdict()
        month_name, day, year = groups["mname"], groups.get("day"), groups.get("year")
        delta = 0.0
        if day is not None:
            if not 1 <= int(day) <= 31:
                return None
            if year is None:
                # with a year, "Feb 30, 2024" is still a (mistyped) date; without
                # one, a day the month does not have is more likely not a date
                if not _is_month_day(_MONTH_NUMBER[month_name[:3].lower()], int(day)):
                    return None
                if month_name.islower() and match.start("day") < match.start("mname"):
                    return None  # "these 2 may interact": a count, then the verb
                delta -= 0.20  # March 15: no year, escalated
        # "march 15", "may 2024": the verb reads the same way; "MAR 2": the
        # medication administration record
        weak = month_name.islower() or (month_name.isupper() and len(month_name) <= 4)
        if (day is None or year is None) and weak:
            delta -= 0.20
        return delta

    @staticmethod
    def _numeric_month_day(match: re.Match[str]) -> float | None:
        a, b = int(match.group("md_a")), int(match.group("md_b"))
        if not (_is_month_day(a, b) or _is_month_day(b, a)):
            return None
        text = match.string
        if _FRACTION_TAIL.match(text, match.end()):
            return None
        if _DATE_LEAD.search(text[max(0, match.start() - 40) : match.start()]):
            return 0.40  # "on 3/15", "DOB: 3/15": into the escalation band
        return 0.0


class AgeOver89Recognizer(RegexRecognizer):
    """Ages over 89, a Safe Harbor date element. Ages 89 and under are not PHI.

    ``93 yrs`` without ``old`` could be a duration, so it is escalated (0.60).
    """

    name: ClassVar[str] = "age_over_89"
    entity_type: ClassVar[EntityType] = EntityType.DATE
    patterns: ClassVar[tuple[Pattern, ...]] = (
        # 92 years old / 92-year-old / 94-yr-old / 93 yrs old / 92 yr. old
        Pattern(
            re.compile(
                r"(?<![\d.])(?P<age>\d{2,3})[-\s]{0,3}(?:years?|yrs?\.?)[-\s]{1,3}old\b",
                re.IGNORECASE,
            ),
            confidence=0.90,
        ),
        # 92 yo / 92 y/o / 92 y.o.
        Pattern(
            re.compile(
                r"(?<![\d.])(?P<age>\d{2,3})\s{0,3}(?:y/o|yo|y\.\s?o\.?)(?!\w)", re.IGNORECASE
            ),
            confidence=0.90,
        ),
        # age: 92 / aged 92 / aged 91 years
        Pattern(
            re.compile(
                r"\baged?\s*:?\s*(?P<age>\d{2,3})\b"
                r"(?:\s{0,3}(?:years?|yrs?)\b(?:[-\s]{1,3}old\b)?)?",
                re.IGNORECASE,
            ),
            confidence=0.90,
        ),
        # 93 yrs / 92 years — no "old", so it may be a duration: escalated
        Pattern(
            re.compile(r"(?<![\d.])(?P<age>\d{2,3})[-\s]{0,3}(?:years?|yrs?)\b", re.IGNORECASE),
            confidence=0.60,
        ),
    )

    def analyze(self, text: str) -> list[Entity]:
        """Keep one entity per age: ``94 years old`` also contains ``94 years``."""
        kept: list[Entity] = []  # non-overlapping, sorted by start
        starts: list[int] = []
        for entity in sorted(super().analyze(text), key=lambda e: (-e.confidence, e.start - e.end)):
            i = bisect.bisect_left(starts, entity.start)
            if i < len(kept) and kept[i].start < entity.end:
                continue
            if i > 0 and kept[i - 1].end > entity.start:
                continue
            starts.insert(i, entity.start)
            kept.insert(i, entity)
        return kept

    def validate(self, match: re.Match[str]) -> float | None:
        return 0.0 if int(match.group("age")) > 89 else None
