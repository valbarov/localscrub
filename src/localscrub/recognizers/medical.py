"""Medical record and health plan identifier recognizers.

These identifiers have no intrinsic format — a bare MRN is indistinguishable
from any other number — so stage 1 only detects the *labeled* forms, where the
label itself is the evidence. Unlabeled instances are context-dependent PHI
and belong to stage 2.

Labeled values have a minimum length but no maximum: a value longer than
usual is taken whole, because cutting it would leave its tail in the text.

A label is a noun for the record (``medical record``, ``chart``, ``policy``,
``encounter``) plus, for most nouns, an ID word (``number``, ``no.``, ``ID``,
``#``). Between label and value come an optional ``is``, colon and number
sign (``recognizers.base.ID_SEPARATOR``); a ``#`` before the value stays
outside the span.

The words of a label are on one line (``recognizers.base.LABEL_GAP``): only
spaces and tabs may stand between them. The value may be on the next line.
"""

from __future__ import annotations

import re
from typing import ClassVar

from localscrub.entities import Entity, EntityType
from localscrub.recognizers.base import (
    ID_SEPARATOR,
    ID_WORD,
    LABEL_GAP,
    LABEL_SPACE,
    Pattern,
    RegexRecognizer,
)

#: label, then: spaces, an optional "is", and the shared separator
_SEP = rf"\s*(?:is\s*)?{ID_SEPARATOR}"
#: for a label with no ID word: an "is" or a colon must be there (a number
#: sign right after the label is an ID word: "insurance #123")
_SEP_REQUIRED = r"\s*(?:is\b|:)\s*(?:#\s*)?"
#: "insurance" and its short forms (insurer, insur., ins.)
_INSURANCE = r"(?:insurance|insurer|insur\b\.?|ins\b\.?)"
#: the full words only, for a label with no ID word: "ins" and "insur" are
#: also short for other words ("Ins:" heads an insulin line)
_INSURANCE_WORD = r"(?:insurance|insurer)"
#: score of a bare ``ID:`` label (escalation band)
_BARE_ID_CONFIDENCE = 0.60
#: a value of 5 or more characters with a digit
_ID_VALUE = r"(?P<id>(?=[A-Za-z-]*\d)[A-Za-z0-9-]{5,})"


class MrnRecognizer(RegexRecognizer):
    """Labeled MRNs at 0.90; a short value (3-4 characters, ``MRN 1234``) at 0.70.

    A short value is still the author's MRN, but ``record # 12``-style labels
    also number other things, so it is escalated rather than accepted.

    Labels: ``MRN``; ``medical record`` and ``med rec`` with or without an ID
    word; ``record``, ``chart``, ``hospital``, ``patient`` and ``pt`` with an
    ID word (``patient ID``, ``chart #``); ``unit number`` / ``unit no.``;
    and the upper-case abbreviations ``MR``, ``EMR`` and ``EHR`` with an ID
    word (``MR# 123``).
    """

    name: ClassVar[str] = "mrn"
    entity_type: ClassVar[EntityType] = EntityType.MRN
    value_lead: ClassVar[str | None] = "A-Za-z-"
    patterns: ClassVar[tuple[Pattern, ...]] = (
        Pattern(
            re.compile(
                r"\b(?:"
                rf"MRN(?:{LABEL_GAP}(?:number|no\.?))?"
                rf"|(?:medical|med\.?){LABEL_GAP}rec(?:ord)?\.?(?:{LABEL_GAP}{ID_WORD})?"
                rf"|(?:record|chart|hospital|patient|pt\.?){LABEL_GAP}{ID_WORD}"
                rf"|unit{LABEL_GAP}(?:number|no\.?)"
                rf"|(?-i:MR|EMR|EHR){LABEL_GAP}{ID_WORD}"
                r")"
                rf"(?:/(?:MRN|patient identifier))?{_SEP}"
                r"(?P<id>"
                r"\d{3} \d{3} \d{3,4}(?!\d)"  # grouped digits: 066 889 980
                r"|\d{2,}/\d{2,}(?![/\d])"  # slashed: 095919/71 (but not a date)
                # A slash after the value continues it (A1234/56): no tail is left.
                r"|(?=[A-Za-z-]*\d)[A-Za-z0-9-]{3,}(?:/[A-Za-z0-9-]+)*"
                r")",
                re.IGNORECASE,
            ),
            confidence=0.90,
            group="id",
        ),
    )

    def validate(self, match: re.Match[str]) -> float | None:
        return 0.0 if len(match.group("id")) >= 5 else -0.20


class LabeledIdRecognizer(RegexRecognizer):
    """Labeled encounter-level numbers, and a bare ``ID:`` label.

    An encounter, visit, case, claim, referral, authorization, admission,
    episode, order or reference number belongs to one patient's care, so it
    is Safe Harbor category (R). These labels need an ID word (``visit
    number``, ``claim #``, ``reference code``) and score 0.85; ``CSN`` and
    ``FIN``, the encounter numbers of two common record systems, stand alone.

    A bare ``ID`` followed by a colon or a number sign (``ID: 40118827``,
    ``Site ID #A-5521``) says an identifier follows but not whose, so it is
    escalated at 0.60. ``patient ID`` and ``member ID`` are found by their
    own recognizers at a higher score and keep their type.
    """

    name: ClassVar[str] = "labeled_id"
    entity_type: ClassVar[EntityType] = EntityType.OTHER_UNIQUE_ID
    value_lead: ClassVar[str | None] = "A-Za-z-"
    patterns: ClassVar[tuple[Pattern, ...]] = (
        Pattern(
            re.compile(
                r"\b(?:"
                r"(?:encounter|visit|case|claim|referral|authori[sz]ation|auth\.?|admission"
                r"|episode|order|requisition|reference|ref\.?|confirmation)"
                rf"{LABEL_GAP}(?:{ID_WORD}|code)"
                rf"|(?-i:CSN|FIN)(?:{LABEL_GAP}{ID_WORD})?"
                rf"){_SEP}{_ID_VALUE}",
                re.IGNORECASE,
            ),
            confidence=0.85,
            group="id",
        ),
        Pattern(
            re.compile(
                rf"(?<![A-Za-z])ID(?:{LABEL_GAP}(?:number|no\.?))?\s*(?:[:#]\s*)+{_ID_VALUE}",
                re.IGNORECASE,
            ),
            confidence=_BARE_ID_CONFIDENCE,
            group="id",
        ),
    )

    def analyze(self, text: str) -> list[Entity]:
        """One entity per value: ``visit ID: 123`` also ends in a bare ``ID:``."""
        entities = super().analyze(text)
        labeled = {(e.start, e.end) for e in entities if e.confidence > _BARE_ID_CONFIDENCE}
        return [
            e
            for e in entities
            if e.confidence > _BARE_ID_CONFIDENCE or (e.start, e.end) not in labeled
        ]


class AccessionIdRecognizer(RegexRecognizer):
    """Labeled lab / report accession and specimen numbers.

    Not a medical record number, but a unique code that leads back to one
    patient's record — Safe Harbor category (R).
    """

    name: ClassVar[str] = "accession_id"
    entity_type: ClassVar[EntityType] = EntityType.OTHER_UNIQUE_ID
    value_lead: ClassVar[str | None] = "A-Za-z/-"
    patterns: ClassVar[tuple[Pattern, ...]] = (
        Pattern(
            re.compile(
                rf"\b(?:accession|specimen){LABEL_GAP}(?:id|number|no\.?|#){_SEP}"
                r"(?P<id>(?=[A-Za-z/-]*\d)[A-Za-z0-9]+(?:[-/][A-Za-z0-9]+)*)",
                re.IGNORECASE,
            ),
            confidence=0.90,
            group="id",
        ),
    )

    def validate(self, match: re.Match[str]) -> float | None:
        return 0.0 if len(match.group("id")) >= 5 else None


class LicenseNumberRecognizer(RegexRecognizer):
    """Labeled clinician identifiers: license, NPI, DEA and staff ID numbers.

    Safe Harbor category (K). Like MRNs these have no reliable intrinsic
    format, so only the labeled forms are detected here.
    """

    name: ClassVar[str] = "license_number"
    entity_type: ClassVar[EntityType] = EntityType.LICENSE_NUMBER
    value_lead: ClassVar[str | None] = "A-Za-z-"
    patterns: ClassVar[tuple[Pattern, ...]] = (
        Pattern(
            re.compile(
                r"\b(?:"
                rf"licen[sc]e{LABEL_GAP}(?:number|no\.?|#)"
                rf"|NPI(?:{LABEL_GAP}(?:number|no\.?|#))?"
                rf"|DEA{LABEL_GAP}(?:number|no\.?|#)"
                rf"|professional{LABEL_SPACE}(?:id|identifier)"
                rf"|(?:clinician|physician|provider|nurse|rn){LABEL_SPACE}(?:id|identifier)"
                rf"){_SEP}{_ID_VALUE}",
                re.IGNORECASE,
            ),
            confidence=0.85,
            group="id",
        ),
    )


class HealthPlanIdRecognizer(RegexRecognizer):
    """Labeled health plan and insurance numbers.

    With an ID word, 0.85: ``member``, ``policy``, ``plan``, ``beneficiary``,
    ``subscriber``, ``coverage``, ``Medicare``, ``Medicaid``, ``health``,
    ``health plan``, ``health card``, the plan kinds ``HMO``, ``PPO`` and
    ``EPO``, and ``insurance`` / ``insurer`` / ``insur.`` / ``ins.`` (alone
    or as ``health insurance``, ``insurance policy``, ``insurance member``,
    ...), as in ``insurance ID: QR-204418`` or ``Medicare number 4410-2381``.
    The Medicare identifiers ``MBI`` and ``HICN`` are ID labels on their own.

    Without an ID word, ``insurance``, ``insurer`` and ``health plan`` (the
    full words, not ``ins.`` or ``insur.``) also name the
    carrier or the kind of cover, so the value must follow an ``is`` or a
    colon (``Insurance: QR-204418``, ``her insurance is QR-204418``) and the
    match is escalated at 0.60.
    """

    name: ClassVar[str] = "health_plan_id"
    entity_type: ClassVar[EntityType] = EntityType.HEALTH_PLAN_ID
    value_lead: ClassVar[str | None] = "A-Za-z-"
    patterns: ClassVar[tuple[Pattern, ...]] = (
        Pattern(
            re.compile(
                r"\b(?:"
                rf"(?:(?:health|medical){LABEL_GAP})?{_INSURANCE}"
                rf"(?:{LABEL_GAP}(?:policy|plan|member|card|coverage))?"
                rf"|health(?:{LABEL_GAP}(?:plan|card))?"
                r"|medicare|medicaid|member|policy|plan|beneficiary|subscriber|coverage"
                r"|(?-i:HMO|PPO|EPO)"
                rf"){LABEL_GAP}{ID_WORD}{_SEP}{_ID_VALUE}",
                re.IGNORECASE,
            ),
            confidence=0.85,
            group="id",
        ),
        Pattern(
            re.compile(
                rf"\b(?-i:MBI|HICN)(?:{LABEL_GAP}{ID_WORD})?{_SEP}{_ID_VALUE}",
                re.IGNORECASE,
            ),
            confidence=0.85,
            group="id",
        ),
        Pattern(
            re.compile(
                rf"\b(?:(?:(?:health|medical){LABEL_GAP})?{_INSURANCE_WORD}"
                rf"(?:{LABEL_GAP}(?:policy|plan|coverage))?"
                rf"|health{LABEL_GAP}plan)"
                rf"{_SEP_REQUIRED}{_ID_VALUE}",
                re.IGNORECASE,
            ),
            confidence=0.60,
            group="id",
        ),
    )
