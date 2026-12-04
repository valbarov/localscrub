"""Medical record and health plan identifier recognizers.

These identifiers have no intrinsic format — a bare MRN is indistinguishable
from any other number — so stage 1 only detects the *labeled* forms, where the
label itself is the evidence. Unlabeled instances are context-dependent PHI
and belong to stage 2.

Labeled values have a minimum length but no maximum: a value longer than
usual is taken whole, because cutting it would leave its tail in the text.
"""

from __future__ import annotations

import re
from typing import ClassVar

from localscrub.entities import EntityType
from localscrub.recognizers.base import Pattern, RegexRecognizer


class MrnRecognizer(RegexRecognizer):
    """Labeled MRNs at 0.90; a short value (3-4 characters, ``MRN 1234``) at 0.70.

    A short value is still the author's MRN, but ``record # 12``-style labels
    also number other things, so it is escalated rather than accepted.
    """

    name: ClassVar[str] = "mrn"
    entity_type: ClassVar[EntityType] = EntityType.MRN
    value_lead: ClassVar[str | None] = "A-Za-z-"
    patterns: ClassVar[tuple[Pattern, ...]] = (
        Pattern(
            re.compile(
                r"\b(?:MRN|medical record (?:number|no\.?)|record\s*#|patient identifier)"
                r"(?:/(?:MRN|patient identifier))?\s*(?:is\s*)?[:#]?\s*"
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
                r"\b(?:accession|specimen)\s*(?:id|number|no\.?|#)\s*(?:is\s*)?[:#]?\s*"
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
                r"licen[sc]e\s*(?:number|no\.?|#)"
                r"|NPI(?:\s*(?:number|no\.?|#))?"
                r"|DEA\s*(?:number|no\.?|#)"
                r"|professional\s+(?:id|identifier)"
                r"|(?:clinician|physician|provider|nurse|rn)\s+(?:id|identifier)"
                r")\s*(?:is\s*)?[:#]?\s*"
                r"(?P<id>(?=[A-Za-z-]*\d)[A-Za-z0-9-]{5,})",
                re.IGNORECASE,
            ),
            confidence=0.85,
            group="id",
        ),
    )


class HealthPlanIdRecognizer(RegexRecognizer):
    name: ClassVar[str] = "health_plan_id"
    entity_type: ClassVar[EntityType] = EntityType.HEALTH_PLAN_ID
    value_lead: ClassVar[str | None] = "A-Za-z-"
    patterns: ClassVar[tuple[Pattern, ...]] = (
        Pattern(
            re.compile(
                r"\b(?:member|policy|plan|beneficiary|subscriber)\s*(?:id|number|no\.?|#)"
                r"\s*[:#]?\s*(?P<id>(?=[A-Za-z-]*\d)[A-Za-z0-9-]{5,})",
                re.IGNORECASE,
            ),
            confidence=0.85,
            group="id",
        ),
    )
