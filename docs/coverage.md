# Entity coverage

What each tier actually detects, per entity type. `EntityType`
(`src/localscrub/entities.py`) names all 18 HIPAA Safe Harbor categories
(45 CFR 164.514(b)(2)(i)(A)-(R)) plus four generic PII types, but a type in
the enum is not a type that is detected. This page is the detection side.
`tests/test_coverage_doc.py` checks the table against the code, so a
recognizer added or removed without updating this page fails CI.

Columns:

- **stage 1** — the default recognizers (`default_recognizers()`), always on.
  `none` means no stage-1 recognizer emits this type.
- **NER** — the optional `[ner]` extra (`--ner`). The model's labels are
  mapped to our types in `recognizers/ner.py`; every other label is dropped.
- **stage 2** — the optional local LLM (`--llm`). `prompted`: the prompt in
  `stage2.py` asks for this type by name. `schema only`: the reply schema
  (`STAGE2_TYPES`) accepts the type, but the prompt does not ask for it
  except as an "unusual identifier format". `no`: the schema rejects it.

| type | Safe Harbor | stage 1 | NER | stage 2 | notes and limits |
|---|---|---|---|---|---|
| `NAME` | (A) | `LabeledNameRecognizer` | yes | prompted | Stage 1 sees only a name that fills a header field at the start of a line (`Patient:`, `Signed by:`, ...; a leading BOM and CRLF line ends are fine): one to three words in one letter case (any alphabet, with `'` and `-`: `José García`, `O'Neil`, `Anne-Marie`), or `Last, First` (`Quimby, Alma`, also `QUIMBY, Alma`). A courtesy title before the name (`Dr`, `Mr`, `Mrs`, `Ms`, `Mx`, `Miss`, `Prof`, with or without a period: `Provider: Dr. Robert Taylor, MD`) is skipped and stays in the output. The value ends at the end of the line, a comma or parenthesis, a tab or two spaces, or another `Label:` on the same line. Always escalated: 0.60, a single word 0.45 (a single word under a bare `Name:` label is not taken). Names in running prose need `--ner` or `--llm`. NER: patient, staff, facility and employer names (i2b2 `PATIENT`, `STAFF`, `HOSP`, `PATORG`; OpenMed `first_name`, `last_name`, `company_name`). |
| `GEO_SUBDIVISION` | (B) | none | yes | prompted | Without `--ner` or `--llm`, street addresses, cities, counties and ZIP codes are left in the text. NER: i2b2 `LOC`; OpenMed `street_address`, `city`, `county`, `state`, `postcode`. No rule implements the three-digit ZIP exception. |
| `DATE` | (C) | `DateRecognizer`, `AgeOver89Recognizer` | no | prompted | Dates: ISO `2024-03-15`; year first with `/` or `.` (`2024/03/15`, `2024.03.15`); month name with day and year (`March 15, 2024`, `15 Mar 2024`, `15-Mar-2024`), also day first with an ordinal (`15th March 2024`, `3rd of March 2024`) and with a two-digit year after an apostrophe (`Mar 15, '24`, `15 Mar '24`); numeric day/month/year with `/` or `-` and a 2- or 4-digit year, or with `.` and a 4-digit year (`03.15.1950`), escalated as ambiguous unless a context word such as `DOB` lifts it. Partial dates, all escalated unless a context word lifts them: month name and day (`March 15`, `Mar 15th`, `15 March`, `15th March`, `3rd of March`); month name and year (`March 2024` and `Mar '24` are accepted at 0.80, but lowercase `may 2024` and all-caps abbreviations are escalated); `03/2024`; a bare `3/15` only right after a date word (`on`, `since`, `from`, `DOB:`, ...) and never before a unit (`1/2 tab`), so doses, vitals and scores stay. Month and day must be a real calendar pair. Not detected: relative dates (`last week`), weekdays, seasons, holidays, `3-15`, a two-digit year after a month name with no apostrophe (`Mar 15, 24`); bare years are excluded by design. Ages: over 89 only, in digits: `92 years old`, `92-year-old`, `94-yr-old`, `93 yrs old`, `92 yo`, `92 y/o`, `92 y.o.`, `age: 92`, `aged 91 years`; `93 yrs` / `92 years` without `old` is escalated (it may be a duration). Not detected: spelled-out ages, birth years that imply an age over 89. |
| `PHONE` | (D) | `PhoneFaxRecognizer` | no | schema only | NANP formats: `(555) 123-4567`, `555-123-4567`, `555.123.4567`, `+1 555 123 4567`; a bare 7-digit `123-4567` is escalated. Ten bare digits (`2025550123`) are escalated if they pass the NANP rules (area code and exchange start with 2-9); otherwise only a context word such as `call` lifts them out of the noise floor, and an area code starting with 0 or 1 is never taken. International numbers need the `+` and 8-15 digits: `+44 20 7946 0958`, `+44 (0)20 7946 0958`, `+49-30-1234567`, `+442079460958`; country-specific forms without the `+` are not detected. An extension (`x221`, `ext. 221`, `extension 221`) is part of the span. |
| `FAX` | (E) | `PhoneFaxRecognizer` | no | schema only | The phone patterns, typed `FAX` when "fax" appears near the number. |
| `EMAIL` | (F) | `EmailRecognizer` | no | schema only | `local@domain.tld`. |
| `SSN` | (G) | `SsnRecognizer` | no | schema only | `123-45-6789` or `123 45 6789` that passes the SSA structure rules; dotted `123.45.6789` is escalated. Any separator style after an `SSN` / `social security number` label. A bare 9-digit run is reported (escalated) only with `SSN` or `social security` nearby. |
| `MRN` | (H) | `MrnRecognizer` | no | schema only | Labeled forms only: `MRN`; `medical record` / `med rec` with or without `number` / `no.` / `ID` / `#`; `record`, `chart`, `hospital`, `patient`, `pt` + `number` / `no.` / `ID` / `identifier` / `#`; `unit number` / `unit no.`; upper-case `MR`, `EMR`, `EHR` + one of those words (`MR# 123`). Between label and value: an optional `is`, colon and `#` (`MRN: #123`); the `#` is not part of the span. Value of 3+ characters with a digit; a 3- or 4-character value (`MRN 1234`) is escalated. Not detected: a bare number, `EMR: 123` (no ID word). |
| `HEALTH_PLAN_ID` | (I) | `HealthPlanIdRecognizer` | no | schema only | Labeled forms only. With `ID` / `number` / `no.` / `identifier` / `#`: `member`, `policy`, `plan`, `beneficiary`, `subscriber`, `coverage`, `Medicare`, `Medicaid`, `health`, `health plan`, `health card`, and `insurance` / `ins.` (also `health insurance`, `insurance policy`, `insurance member`, ...). Without an ID word, `insurance` / `insurer` / `health plan` need an `is` or a colon before the value (`Insurance: QR-204418`) and are escalated; the short forms `ins.` and `insur.` are a label only with an ID word. Value of 5+ characters with a digit. Not detected: `insurance policy QR-204418` (no ID word, no colon), `his plan is QR-204418`, `Ins: QR-204418`. |
| `ACCOUNT_NUMBER` | (J) | `AccountNumberRecognizer` | no | schema only | Labeled forms only (`account`, `acct`), value of 5+ characters with a digit. |
| `LICENSE_NUMBER` | (K) | `LicenseNumberRecognizer` | no | schema only | Labeled forms only: `license number` / `no.` / `#` (including a driver's license), `NPI`, `DEA number`, `professional ID`, `clinician` / `physician` / `provider` / `nurse` / `RN` `ID`. Not in the evaluation corpora. |
| `VEHICLE_ID` | (L) | none | no | schema only | VINs and license plates are not detected (`license plate 7ABC123` is not a license-number label). Not in the evaluation corpora. |
| `DEVICE_ID` | (M) | none | no | schema only | Device identifiers and serial numbers are not detected. Not in the evaluation corpora. |
| `URL` | (N) | `UrlRecognizer` | no | schema only | `http://` / `https://` URLs; `www.` hosts are escalated. Sentence punctuation after a URL (`.,;:!?`) is not part of the span. Bare domains (`example.com`) are not detected. |
| `IP_ADDRESS` | (O) | `IpAddressRecognizer` | no | schema only | IPv4 and IPv6, validated with `ipaddress`; a dotted quad after `v` / `version` is escalated. |
| `BIOMETRIC_ID` | (P) | none | no | schema only | Not detected. Not in the evaluation corpora. |
| `FULL_FACE_PHOTO` | (Q) | none | no | no | Cannot occur in text input. |
| `OTHER_UNIQUE_ID` | (R) | `AccessionIdRecognizer`, `LabeledIdRecognizer` | no | prompted | Stage 1: labeled accession and specimen numbers; labeled encounter-level numbers (`encounter`, `visit`, `case`, `claim`, `referral`, `authorization`, `admission`, `episode`, `order`, `requisition`, `reference`, `confirmation` + `number` / `no.` / `ID` / `#` / `code`; upper-case `CSN`, `FIN`), value of 5+ characters with a digit; a bare `ID` followed by a colon or `#` (`ID: 20441877`, `Site ID #A-55210`) is escalated. The bare `ID` rule cannot tell whose identifier it is, so it also takes the ID of an organization or a document (`Tax ID:`, `Payer ID:`, `Protocol ID:`, `Form ID:`); this over-redaction is kept on purpose, because a patient's ID under an unknown label must not pass. Stage 2 is asked for identifying details such as occupations and life events. Not in the evaluation corpora. |
| `CREDIT_CARD` | — | `CreditCardRecognizer` | no | schema only | 13-19 digits, optionally space- or dash-separated; the Luhn check must pass. |
| `PASSPORT` | — | none | no | schema only | Not detected. Not in the evaluation corpora. |
| `NATIONAL_ID` | — | none | no | schema only | Not detected. Not in the evaluation corpora. |
| `SECRET` | — | none | no | schema only | API keys, tokens and passwords are not detected. Not in the evaluation corpora. |

"Not in the evaluation corpora" means no corpus in [results.md](results.md)
plants this type, so there is no accuracy number for it in any tier. For
the `schema only` types, stage 2 may return them, but nothing measures how
often it does.

Labeled forms (`MRN`, `HEALTH_PLAN_ID`, `ACCOUNT_NUMBER`, `LICENSE_NUMBER`,
`OTHER_UNIQUE_ID`): the words of a label must be on one line, with only
spaces or tabs between them. `Order` at the end of one line and `Code:
E0601` at the start of the next are not the label `order code`. The value
may be on the line after its label (`MRN:`, then `4471902`). A label that
is wrapped in the middle (`visit`, then `number: 20441877`) is not
detected; if the second line starts with `ID:` or `ID #`, the bare `ID`
rule still takes the value, escalated.

In short: with the default install, stage 1 detects 14 types, several of
them only in labeled forms; `--ner` adds names in prose and geographic
subdivisions; `--llm` can add any type except
`FULL_FACE_PHOTO`. Vehicle, device and biometric identifiers (Safe Harbor
L, M, P), passports, national IDs and secrets have no rule or NER coverage
at all. None of this is a claim of Safe Harbor compliance; see the
[threat model](threat-model.md).
