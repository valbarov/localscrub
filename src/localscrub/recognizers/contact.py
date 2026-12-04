"""Email, phone, and fax recognizers."""

from __future__ import annotations

import re
from collections.abc import Iterator
from typing import ClassVar

from localscrub.entities import EntityType
from localscrub.recognizers.base import Pattern, RegexRecognizer

_LOCAL_CHAR = r"[A-Za-z0-9._%+-]"
_EMAIL = rf"{_LOCAL_CHAR}+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+"
#: the address without the left boundary; used only right after a previous match
_EMAIL_AT = re.compile(_EMAIL)


class EmailRecognizer(RegexRecognizer):
    """Email addresses; the whole local part is taken, with no length limit.

    The pattern starts only where a run of local-part characters starts. A
    search that could start anywhere would retry from every character of a
    long run with no ``@`` (a base64 blob, a hex dump) and take quadratic
    time. Starting at the run start finds the same addresses: if an address
    starts inside a run, it also starts one character earlier.
    """

    name: ClassVar[str] = "email"
    entity_type: ClassVar[EntityType] = EntityType.EMAIL
    patterns: ClassVar[tuple[Pattern, ...]] = (
        Pattern(re.compile(rf"(?<!{_LOCAL_CHAR}){_EMAIL}"), confidence=0.95),
    )

    def _matches(self, pattern: Pattern, text: str) -> Iterator[re.Match[str]]:
        """The matches ``finditer`` of the unbounded pattern would give, in linear time.

        A scan resumes at the end of the previous match, so an address may
        start there even after a local-part character (``a@b.org_c@d.org``
        holds two). Only that position is tried without the left boundary.
        """
        pos, resumed = 0, False
        while True:
            match = _EMAIL_AT.match(text, pos) if resumed else None
            if match is None:
                match = pattern.regex.search(text, pos)
            if match is None:
                return
            yield match
            pos, resumed = match.end(), True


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
