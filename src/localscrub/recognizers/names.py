"""Label-anchored person names — the one kind of name a rule can see.

Names in running prose are not regex-able and stay with the NER extra and
stage 2. But a header field such as ``Patient: thora mcnell`` or
``Validated by: SYMPHONI CICALO`` names its own content, exactly like
``MRN:`` does, and pretrained NER models are weakest there: they were
trained on mixed-case text and routinely miss names typed in all caps or
all lowercase.

The match is deliberately narrow — the field must start a line, and the
*whole* value up to the end of the line (or a comma / parenthesis, where
credentials and comments begin; or a tab, two spaces or another
``Label:``, where the next field begins) must look like a name: one to
three name-shaped words (any alphabet, with ``'`` and ``-``) in one
consistent letter case, or ``Last, First``. A courtesy title before the
name (``Provider: Dr. Robert Taylor, MD``) is skipped and stays outside the
span. It is also deliberately
unsure of itself: 0.60 sits in the escalation band (0.45 for a single
word), so a hit is redacted fail-closed and flagged for stage 2 rather
than asserted. Where the NER extra finds the same name its higher
confidence wins the overlap.
"""

from __future__ import annotations

import re
from typing import ClassVar

from localscrub.entities import EntityType
from localscrub.recognizers.base import Pattern, RegexRecognizer

_LETTER = r"[^\W\d_]"  # any Unicode letter: José, García, Zoë
_WORD = rf"(?:{_LETTER}(?:{_LETTER}|['’\-])*{_LETTER}|{_LETTER}\.?)"

#: credentials and suffixes that may follow a comma: "Gilde, MD" is not "Last, First"
_CREDENTIAL = (
    r"(?:MD|DO|RN|NP|PA|PhD|MBBS|MBChB|FNP|APRN|ARNP|CNP|DNP|DPM|DDS|DMD|PharmD|LPN|LVN"
    r"|CNA|CRNA|MSN|BSN|FACP|FACS|MPH|MS|MA|LCSW|PT|DPT|OT|RD|Jr|Sr|II|III|IV)\b"
)

#: a courtesy title between the label and the name; evidence, never part of
#: the span ("Dr. ", "Mr ", "MRS. ", also "Dr.Taylor")
_TITLE = r"(?:(?:Dr|Mr|Mrs|Ms|Mx|Miss|Prof)(?:\.[ \t]*|[ \t]+))?"

#: where a name value ends: the end of the line (also before a CR), a comma or
#: parenthesis, a tab or two spaces (the next column), or another "Label:"
_NAME_END = (
    r"(?=[ \t]*(?:\r?$|,|\()|\t|  "
    rf"|[ \t]+{_LETTER}[\w/#.]*(?:[ \t]{_LETTER}[\w/#.]*){{0,2}}[ \t]*:)"
)

#: values that follow these labels but are not names; all compared lowercased
_NOT_NAMES = frozenset(
    """
    a an and are as at be by for from has have in is no not of on or per the to was were with
    yes declined refused deceased anonymous ambulatory afebrile inpatient outpatient test
    reports denies states complains presents feels
    mother father parent spouse wife husband son daughter brother sister sibling guardian friend
    system admin administrator automated interface pharmacist technician therapist interpreter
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
                r"^[ \t﻿]*(?P<label>"
                r"patient(?: name)?|name|guarantor|next of kin|emergency contact"
                r"|(?:[a-z]+ ){0,2}(?:clinician|physician|provider|nurse|doctor)"
                r"|(?:electronically )?(?:signed|documented|validated|completed|dictated"
                r"|reviewed|reported|verified)(?: and [a-z]+)? by"
                r")[ \t]*:[ \t]*" + _TITLE + r"(?P<name>"
                # Quimby, Alma / QUIMBY, Alma M.
                rf"{_WORD}(?: {_WORD})?,[ \t]*(?!{_CREDENTIAL}){_WORD}(?: {_WORD})?"
                # Alma Quimby / Ana Maria Lopez / Alma
                rf"|{_WORD}(?: {_WORD}){{0,2}}"
                r")" + _NAME_END,
                re.IGNORECASE | re.MULTILINE,
            ),
            confidence=0.60,
            group="name",
        ),
    )

    def validate(self, match: re.Match[str]) -> float | None:
        value = match.group("name")
        surname, _, given = value.rpartition(",")
        words = value.replace(",", " ").split()
        if any(word.lower().rstrip(".") in _NOT_NAMES for word in words):
            return None
        full = [w for w in words if len(w.rstrip(".")) > 1]  # initials have no case
        if not full:
            return None
        styles = {_case_style(word) for word in full}
        if "mixed" in styles:
            return None
        if len(styles) > 1:
            # "QUIMBY, Alma": an upper-case surname before title-case given names
            given_styles = {_case_style(w) for w in given.split() if len(w.rstrip(".")) > 1}
            surname_styles = {_case_style(w) for w in surname.split() if len(w.rstrip(".")) > 1}
            if not (surname and given_styles == {"title"} and surname_styles == {"upper"}):
                return None
        if len(words) == 1:
            # One word is weaker evidence, and a bare "Name:" field also heads
            # drug and device lists.
            return None if match.group("label").lower() == "name" else -0.15
        return 0.0


def _case_style(word: str) -> str:
    if word.isupper():
        return "upper"
    if word.islower():
        return "lower"
    return "title" if word[0].isupper() else "mixed"
