"""Fabricated identifier values for the synthetic corpus.

Value policy
------------
Every value is synthetic, and drawn from a reserved range wherever one exists
(the same policy as ``tests/conftest.py``):

- phone/fax numbers: NANP 555-01XX (reserved fictional range)
- emails/URLs: example.com / example.org / example.net (RFC 2606)
- IP addresses: 192.0.2.x, 198.51.100.x, 203.0.113.x (RFC 5737 TEST-NET)
- card numbers: random Luhn-valid numbers on major-industry test prefixes
- SSNs: structurally valid random digit strings tied to no person
- names: random pairings from small built-in lists — combinations, not records
- streets/cities: invented; MRNs/accounts/plan IDs: random digits

No value is copied from any real record, clinical source, or person.

Format policy
-------------
By default each identifier is written in one of a few plain formats, and the
published benchmark corpora depend on exactly those draws. ``Fabricator(rng,
wide_formats=True)`` writes dates, record numbers and plan IDs in the wider
set of formats people use in notes and messages (``15th March 2024``, ``Mar
15, '24``, ``QR-204418``) and adds encounter numbers. The wide set is
written from how such identifiers are formatted in general, not from what
the recognizers accept, so a corpus built with it can show a format that
stage 1 leaves in the text.
"""

from __future__ import annotations

import random
from datetime import date

from localscrub.recognizers.financial import luhn_ok

_FIRST_NAMES = (
    "Alma",
    "Bennett",
    "Camila",
    "Darius",
    "Elena",
    "Farid",
    "Greta",
    "Hollis",
    "Imani",
    "Jonas",
    "Katya",
    "Lionel",
    "Marisol",
    "Nadia",
    "Otto",
    "Priya",
    "Quentin",
    "Rosalind",
    "Silas",
    "Tamsin",
    "Ulysses",
    "Vera",
    "Wendell",
    "Yusuf",
)
_LAST_NAMES = (
    "Ashcombe",
    "Bellweather",
    "Cardenas",
    "Dremel",
    "Eastvale",
    "Fenwick",
    "Garrows",
    "Halloway",
    "Ivers",
    "Jastrow",
    "Kellerman",
    "Lindqvist",
    "Marchetti",
    "Norwood",
    "Okafor",
    "Pemberton",
    "Quimby",
    "Rasmussen",
    "Sablewood",
    "Tarrant",
    "Underhill",
    "Vestergaard",
    "Whitlock",
    "Yarrow",
)
_STREET_NAMES = (
    "Alder",
    "Birchwood",
    "Copperfield",
    "Dunmore",
    "Elmhurst",
    "Foxglove",
    "Grangemill",
    "Harrowgate",
    "Juniper",
    "Kestrel",
    "Larkspur",
    "Mossbank",
)
_STREET_SUFFIXES = ("St", "Ave", "Rd", "Ln", "Blvd", "Ct")
_CITIES = (
    "Fairmont Hollow",
    "Cedar Vale",
    "Marrow Springs",
    "Quarry Bend",
    "Lantern Hill",
    "Westhaven",
    "Bramblewood",
    "Sorrel Creek",
)
_STATES = ("OH", "PA", "MN", "CO", "NC", "OR", "VT", "NM")
_ID_LETTERS = "ABCDEFGHJKLMNPRSTUVWXYZ"
_MONTHS = (
    "January",
    "February",
    "March",
    "April",
    "May",
    "June",
    "July",
    "August",
    "September",
    "October",
    "November",
    "December",
)
_AREA_CODES = ("212", "303", "412", "503", "614", "704", "802", "919")
_EMAIL_DOMAINS = ("example.com", "example.org", "example.net")
_TEST_NETS = ("192.0.2", "198.51.100", "203.0.113")
_URL_HOSTS = ("portal.example.org", "www.example.com", "results.example.net")
_URL_PATHS = ("visit-summary", "lab-results", "patient/records", "billing/statement")
_CARD_PREFIXES = ("4", "51", "55", "6011")


def _ordinal_suffix(day: int) -> str:
    if 11 <= day % 100 <= 13:
        return "th"
    return {1: "st", 2: "nd", 3: "rd"}.get(day % 10, "th")


class Fabricator:
    """Draws synthetic identifier values from a shared seeded ``random.Random``."""

    def __init__(self, rng: random.Random, *, wide_formats: bool = False) -> None:
        self.rng = rng
        #: draw from the wider format set (see "Format policy" above)
        self.wide_formats = wide_formats

    def _letters(self, count: int) -> str:
        return "".join(self.rng.choice(_ID_LETTERS) for _ in range(count))

    def _digits(self, count: int) -> str:
        return "".join(str(self.rng.randrange(10)) for _ in range(count))

    def name(self) -> str:
        return f"{self.rng.choice(_FIRST_NAMES)} {self.rng.choice(_LAST_NAMES)}"

    def street_address(self) -> str:
        number = self.rng.randint(10, 9899)
        street = self.rng.choice(_STREET_NAMES)
        suffix = self.rng.choice(_STREET_SUFFIXES)
        return f"{number} {street} {suffix}"

    def city_state_zip(self) -> str:
        city = self.rng.choice(_CITIES)
        state = self.rng.choice(_STATES)
        return f"{city}, {state} {self.rng.randint(10000, 99499)}"

    def address(self) -> str:
        """One full postal address — a single identifier, a single gold span."""
        return f"{self.street_address()}, {self.city_state_zip()}"

    def date(self) -> str:
        d = date(self.rng.randint(2019, 2025), self.rng.randint(1, 12), self.rng.randint(1, 28))
        if self.wide_formats:
            return self._wide_date(d)
        style = self.rng.randrange(4)
        if style == 0:
            return d.isoformat()
        if style == 1:
            return f"{_MONTHS[d.month - 1]} {d.day}, {d.year}"
        if style == 2:
            return f"{d.day} {_MONTHS[d.month - 1]} {d.year}"
        return f"{d.month}/{d.day}/{d.year}"

    def _wide_date(self, d: date) -> str:
        month = _MONTHS[d.month - 1]
        short = month[:3]
        ordinal = f"{d.day}{_ordinal_suffix(d.day)}"
        year2 = f"{d.year % 100:02d}"
        styles = (
            d.isoformat(),
            f"{month} {d.day}, {d.year}",
            f"{d.day} {month} {d.year}",
            f"{d.month}/{d.day}/{d.year}",
            f"{short} {d.day}, {d.year}",
            f"{short}. {d.day}, {d.year}",
            f"{month} {ordinal}, {d.year}",
            f"{ordinal} {month} {d.year}",
            f"{ordinal} of {month} {d.year}",
            f"{d.day} {short} {d.year}",
            f"{d.day}-{short}-{d.year}",
            f"{short} {d.day}, '{year2}",
            f"{month} {ordinal} '{year2}",
            f"{ordinal} {short} '{year2}",
            f"{d.month:02d}/{d.day:02d}/{year2}",
            f"{d.year}/{d.month:02d}/{d.day:02d}",
        )
        return self.rng.choice(styles)

    def age_over_89(self) -> str:
        age = self.rng.randint(90, 103)
        style = self.rng.randrange(3)
        if style == 0:
            return f"{age}-year-old"
        if style == 1:
            return f"{age} yo"
        return f"aged {age}"

    def phone(self) -> str:
        area = self.rng.choice(_AREA_CODES)
        line = f"01{self.rng.randint(0, 99):02d}"
        style = self.rng.randrange(3)
        if style == 0:
            return f"({area}) 555-{line}"
        if style == 1:
            return f"{area}-555-{line}"
        return f"+1 {area} 555 {line}"

    def email(self, name: str | None = None) -> str:
        if name is None:
            name = self.name()
        first, last = name.lower().split(" ", 1)
        local = f"{first}.{last.replace(' ', '')}"
        return f"{local}@{self.rng.choice(_EMAIL_DOMAINS)}"

    def ssn(self) -> str:
        area = self.rng.randint(1, 899)
        if area == 666:
            area = 667
        group = self.rng.randint(1, 99)
        serial = self.rng.randint(1, 9999)
        return f"{area:03d}-{group:02d}-{serial:04d}"

    def mrn(self) -> str:
        if self.wide_formats:
            style = self.rng.randrange(6)
            if style == 1:
                return f"{self._letters(self.rng.randint(2, 3))}-{self._digits(6)}"
            if style == 2:
                return f"{self._letters(1)}{self._digits(8)}"
            if style == 3:
                return f"{self._digits(6)}-{self._letters(2)}"
            if style == 4:
                return f"{self._digits(3)} {self._digits(3)} {self._digits(3)}"
            if style == 5:
                return f"{self._digits(6)}/{self._digits(2)}"
        return str(self.rng.randint(1_000_000, 99_999_999))

    def health_plan_id(self) -> str:
        if self.wide_formats:
            style = self.rng.randrange(5)
            if style == 1:
                return f"{self._letters(self.rng.randint(2, 3))}-{self._digits(6)}"
            if style == 2:
                return self._digits(9)
            if style == 3:
                return f"{self._digits(4)}-{self._digits(4)}"
            if style == 4:
                return f"{self._digits(3)}-{self._digits(4)}-{self._digits(3)}"
        letters = "".join(self.rng.choice("ABCDEFGHJKLMNPRSTUVWXYZ") for _ in range(3))
        return f"{letters}{self.rng.randint(10_000_000, 99_999_999)}"

    def encounter_id(self) -> str:
        """An encounter, visit, case or claim number (wide format set only)."""
        style = self.rng.randrange(4)
        if style == 0:
            return self._digits(self.rng.randint(8, 10))
        if style == 1:
            return f"{self._letters(1)}-{self._digits(7)}"
        if style == 2:
            return f"{self._letters(2)}{self._digits(8)}"
        return f"{self._digits(4)}-{self._digits(5)}"

    def account_number(self) -> str:
        return str(self.rng.randint(10_000_000, 9_999_999_999))

    def url(self) -> str:
        return f"https://{self.rng.choice(_URL_HOSTS)}/{self.rng.choice(_URL_PATHS)}"

    def ip_address(self) -> str:
        return f"{self.rng.choice(_TEST_NETS)}.{self.rng.randint(1, 254)}"

    def credit_card(self) -> str:
        prefix = self.rng.choice(_CARD_PREFIXES)
        body = prefix + "".join(str(self.rng.randrange(10)) for _ in range(15 - len(prefix)))
        check = next(d for d in "0123456789" if luhn_ok(body + d))
        digits = body + check
        if self.rng.randrange(2):
            return " ".join(digits[i : i + 4] for i in range(0, 16, 4))
        return digits
