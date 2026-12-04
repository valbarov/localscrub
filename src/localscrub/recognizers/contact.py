"""Email, phone, and fax recognizers."""

from __future__ import annotations

import re
from typing import ClassVar

from localscrub.entities import EntityType
from localscrub.recognizers.base import Pattern, RegexRecognizer


class EmailRecognizer(RegexRecognizer):
    name: ClassVar[str] = "email"
    entity_type: ClassVar[EntityType] = EntityType.EMAIL
    patterns: ClassVar[tuple[Pattern, ...]] = (
        Pattern(
            re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+"),
            confidence=0.95,
        ),
    )


#: An optional extension after a number: ``x221``, ``ext. 221``, ``, extension 221``.
#: It is part of the span, so the extension never stays in the text.
_EXT = r"(?:,?[ \t]*(?i:x|ext\.?|extension)[ \t]*\d{1,6}(?!\d))?"

#: The end of a number: no digit follows, and no ``-``/``.`` that continues the token.
_END = r"(?!\d|[-.]\d)"


class PhoneFaxRecognizer(RegexRecognizer):
    """Phone numbers; emitted as FAX when 'fax' appears in the context window.

    NANP formats with separators are 0.70 (accepted with a context word such
    as ``phone`` or ``call``). A bare 7-digit local number is plausible but
    weak (0.50). International numbers need the leading ``+`` and a country
    code (0.70); country-specific forms without the ``+`` are not detected.

    Ten bare digits (``2025550123``) are as likely an ID as a phone number,
    so they are only taken when they pass the NANP rules (area code and
    exchange start with 2-9) and then at 0.45, in the escalation band; one
    that breaks the exchange rule (``5551234567``) is noise-floor (0.30) and
    reported only when a context word lifts it.
    """

    name: ClassVar[str] = "phone"
    entity_type: ClassVar[EntityType] = EntityType.PHONE
    patterns: ClassVar[tuple[Pattern, ...]] = (
        # (555) 123-4567, +1 (555) 123-4567
        Pattern(
            re.compile(r"(?<!\d)(?:\+?1[-. ]?)?\(\d{3}\)\s?\d{3}[-. ]\d{4}(?!\d)" + _EXT),
            confidence=0.70,
        ),
        # 555-123-4567, 555.123.4567, +1 555 123 4567
        Pattern(
            re.compile(r"(?<![\d-])(?:\+?1[-. ])?\d{3}[-. ]\d{3}[-. ]\d{4}(?![\d-])" + _EXT),
            confidence=0.70,
        ),
        # 7-digit local: 123-4567
        Pattern(
            re.compile(r"(?<![\d-])\d{3}[-.]\d{4}(?![\d-])" + _EXT),
            confidence=0.50,
        ),
        # bare 10 digits: 2025550123 (NANP-checked in validate)
        Pattern(
            re.compile(
                r"(?<![\w+./-])(?P<area>\d{3})(?P<exchange>\d{3})\d{4}(?!\w|[/-]|\.\d)" + _EXT
            ),
            confidence=0.45,
        ),
        # international with separators: +44 20 7946 0958, +33 1 23 45 67 89,
        # +44 (0)20 7946 0958, +49-30-1234567
        Pattern(
            re.compile(
                r"(?<![\w+])(?P<intl>\+[1-9]\d{0,2}"
                r"(?:[ \t]?\(\d{1,4}\)[ .-]?\d{1,8}|[ .-]\d{1,8})(?:[ .-]\d{1,8}){1,5})"
                + _END
                + _EXT
            ),
            confidence=0.70,
        ),
        # international, compact E.164: +442079460958
        Pattern(
            re.compile(r"(?<![\w+])(?P<intl>\+[1-9]\d{7,14})" + _END + _EXT),
            confidence=0.70,
        ),
    )
    context_words: ClassVar[frozenset[str]] = frozenset(
        {"phone", "cell", "mobile", "tel", "call", "fax", "reach"}
    )

    def validate(self, match: re.Match[str]) -> float | None:
        groups = match.groupdict()
        if groups.get("intl"):
            digits = sum(ch.isdigit() for ch in groups["intl"])
            return 0.0 if 8 <= digits <= 15 else None
        if groups.get("area"):
            if groups["area"][0] in "01":
                return None  # no NANP area code starts with 0 or 1
            if groups["exchange"][0] in "01":
                return -0.15  # not a dialable NANP exchange: noise-floor
        return 0.0

    def entity_type_for(self, match: re.Match[str], window: str) -> EntityType:
        if "fax" in window:
            return EntityType.FAX
        return EntityType.PHONE
