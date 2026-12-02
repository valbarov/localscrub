"""Label-anchored person names — the one kind of name a rule can see.

Names in running prose are not regex-able and stay with the NER extra and
stage 2. But a header field such as ``Patient: thora mcnell`` or
``Validated by: SYMPHONI CICALO`` names its own content, exactly like
``MRN:`` does, and pretrained NER models are weakest there: they were
trained on mixed-case text and routinely miss names typed in all caps or
all lowercase.

The match is deliberately narrow — the field must start a line, and the
*whole* value up to the end of the line (or a comma / parenthesis, where
credentials and comments begin) must look like a name: two or three
name-shaped words in one consistent letter case. It is also deliberately
unsure of itself: 0.60 sits in the escalation band, so a hit is redacted
fail-closed and flagged for stage 2 rather than asserted. Where the NER
extra finds the same name its higher confidence wins the overlap.
"""

from __future__ import annotations

import re
from typing import ClassVar

from localscrub.entities import EntityType
from localscrub.recognizers.base import Pattern, RegexRecognizer

_WORD = r"(?:[A-Za-z][A-Za-z'’\-]*[A-Za-z]|[A-Z]\.?)"

#: values that follow these labels but are not names; all compared lowercased
_NOT_NAMES = frozenset(
    """
    a an and are as at be by for from has have in is no not of on or per the to was were with
    alert awake stable unstable resting sleeping comfortable cooperative oriented confused
    male female man woman boy girl adult child infant unknown none pending same self see seen
    aware present absent notified informed called paged on-call
    medicine medical surgery surgical service services team staff clinic care unit ward
    department emergency internal family general primary nursing cardiology neurology oncology
    pediatrics psychiatry radiology pathology laboratory pharmacy therapy
    attending resident consultant hospitalist specialist surgeon physician nurse
    """.split()  # noqa: SIM905 - a word list reads better as prose
)


class LabeledNameRecognizer(RegexRecognizer):
    name: ClassVar[str] = "labeled_name"
    entity_type: ClassVar[EntityType] = EntityType.NAME
    patterns: ClassVar[tuple[Pattern, ...]] = (
        Pattern(
            re.compile(
                r"^[ \t]*(?:"
                r"patient(?: name)?|name|guarantor|next of kin|emergency contact"
                r"|(?:[a-z]+ ){0,2}(?:clinician|physician|provider|nurse|doctor)"
                r"|(?:electronically )?(?:signed|documented|validated|completed|dictated"
                r"|reviewed|reported|verified)(?: and [a-z]+)? by"
                r")[ \t]*:[ \t]*"
                rf"(?P<name>{_WORD}(?: {_WORD}){{1,2}})"
                r"(?=[ \t]*(?:$|,|\())",
                re.IGNORECASE | re.MULTILINE,
            ),
            confidence=0.60,
            group="name",
        ),
    )

    def validate(self, match: re.Match[str]) -> float | None:
        words = match.group("name").split()
        if any(word.lower().rstrip(".") in _NOT_NAMES for word in words):
            return None
        full = [w for w in words if len(w.rstrip(".")) > 1]  # initials have no case
        if not full:
            return None
        styles = {_case_style(word) for word in full}
        return 0.0 if len(styles) == 1 and "mixed" not in styles else None


def _case_style(word: str) -> str:
    if word.isupper():
        return "upper"
    if word.islower():
        return "lower"
    return "title" if word[0].isupper() else "mixed"
