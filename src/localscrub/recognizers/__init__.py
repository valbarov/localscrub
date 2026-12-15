"""Stage-1 recognizers: regex + dictionary + checksum detection.

NAME and GEO_SUBDIVISION are not regex-able beyond label-anchored names
(``Patient: ...``); install the ``[ner]`` extra and
add ``NerRecognizer`` (or use stage 2) — see ROADMAP.md. Several types have
no recognizer at all; docs/coverage.md lists what each tier detects.
"""

from localscrub.recognizers.base import Pattern, Recognizer, RegexRecognizer
from localscrub.recognizers.contact import EmailRecognizer, PhoneFaxRecognizer
from localscrub.recognizers.dates import AgeOver89Recognizer, DateRecognizer
from localscrub.recognizers.financial import AccountNumberRecognizer, CreditCardRecognizer
from localscrub.recognizers.government import SsnRecognizer
from localscrub.recognizers.medical import (
    AccessionIdRecognizer,
    HealthPlanIdRecognizer,
    LabeledIdRecognizer,
    LicenseNumberRecognizer,
    MrnRecognizer,
)
from localscrub.recognizers.names import LabeledNameRecognizer
from localscrub.recognizers.ner import NerBackend, NerRecognizer
from localscrub.recognizers.network import IpAddressRecognizer, UrlRecognizer

__all__ = [
    "AccessionIdRecognizer",
    "AccountNumberRecognizer",
    "AgeOver89Recognizer",
    "CreditCardRecognizer",
    "DateRecognizer",
    "EmailRecognizer",
    "HealthPlanIdRecognizer",
    "IpAddressRecognizer",
    "LabeledIdRecognizer",
    "LabeledNameRecognizer",
    "LicenseNumberRecognizer",
    "MrnRecognizer",
    "NerBackend",
    "NerRecognizer",
    "Pattern",
    "PhoneFaxRecognizer",
    "Recognizer",
    "RegexRecognizer",
    "SsnRecognizer",
    "UrlRecognizer",
    "default_recognizers",
]


def default_recognizers() -> tuple[Recognizer, ...]:
    """The stage-1 recognizer set, one instance each (NER extra not included)."""
    return (
        EmailRecognizer(),
        PhoneFaxRecognizer(),
        UrlRecognizer(),
        IpAddressRecognizer(),
        CreditCardRecognizer(),
        AccountNumberRecognizer(),
        SsnRecognizer(),
        MrnRecognizer(),
        HealthPlanIdRecognizer(),
        AccessionIdRecognizer(),
        LabeledIdRecognizer(),
        LicenseNumberRecognizer(),
        DateRecognizer(),
        AgeOver89Recognizer(),
        LabeledNameRecognizer(),
    )
