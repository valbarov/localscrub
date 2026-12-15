"""Hand-written format variants for stage 1, one row per real-world format.

The default synthetic corpus only plants formats the recognizers already
know, so its scores cannot show a format that stage 1 leaves in the text
(``generate_corpus(..., wide_formats=True)`` plants a wider set). This table can:
each row is ``(text, type, exact span, band)`` where ``band`` is ``"accept"``
(at or above the accept threshold) or ``"escalate"`` (redacted by default and
flagged for stage 2). ``NEGATIVES`` must come out of ``scrub()`` unchanged.

All values are made up (see the data policy in ``conftest.py``).
"""

from localscrub.entities import EntityType

ACCEPT = "accept"
ESCALATE = "escalate"

VARIANTS: list[tuple[str, EntityType, str, str]] = [
    # --- phone / fax -------------------------------------------------------
    ("Call 555-123-4567 today.", EntityType.PHONE, "555-123-4567", ACCEPT),
    ("Cell: (555) 015-0123.", EntityType.PHONE, "(555) 015-0123", ACCEPT),
    ("Reach her at 555.015.0123.", EntityType.PHONE, "555.015.0123", ACCEPT),
    ("Phone +1 555 015 0123.", EntityType.PHONE, "+1 555 015 0123", ACCEPT),
    ("Number 555-0123 on file.", EntityType.PHONE, "555-0123", ESCALATE),
    ("Contact 2025550123 if needed.", EntityType.PHONE, "2025550123", ESCALATE),
    ("Callback number 2025550123.", EntityType.PHONE, "2025550123", ESCALATE),
    ("Call 5551234567 today.", EntityType.PHONE, "5551234567", ESCALATE),
    ("Call 555-123-4567 x221 today.", EntityType.PHONE, "555-123-4567 x221", ACCEPT),
    ("Call 555-123-4567 ext. 221 today.", EntityType.PHONE, "555-123-4567 ext. 221", ACCEPT),
    ("Phone 555-015-0123, extension 4.", EntityType.PHONE, "555-015-0123, extension 4", ACCEPT),
    ("Call +44 20 7946 0958 today.", EntityType.PHONE, "+44 20 7946 0958", ACCEPT),
    ("Contact +44 20 7946 0958 abroad.", EntityType.PHONE, "+44 20 7946 0958", ESCALATE),
    ("Phone +33 1 23 45 67 89.", EntityType.PHONE, "+33 1 23 45 67 89", ACCEPT),
    ("Phone +44 (0)20 7946 0958.", EntityType.PHONE, "+44 (0)20 7946 0958", ACCEPT),
    ("Phone +49-30-1234567.", EntityType.PHONE, "+49-30-1234567", ACCEPT),
    ("Phone +442079460958.", EntityType.PHONE, "+442079460958", ACCEPT),
    ("Fax 555-015-0123 now.", EntityType.FAX, "555-015-0123", ACCEPT),
    # --- SSN ---------------------------------------------------------------
    ("SSN 123-45-6789.", EntityType.SSN, "123-45-6789", ACCEPT),
    ("Value 123 45 6789 noted.", EntityType.SSN, "123 45 6789", ACCEPT),
    ("SSN 123.45.6789 on file.", EntityType.SSN, "123.45.6789", ACCEPT),
    ("Value 123.45.6789 noted.", EntityType.SSN, "123.45.6789", ESCALATE),
    # --- dates: full -------------------------------------------------------
    ("Seen 2024-03-15.", EntityType.DATE, "2024-03-15", ACCEPT),
    ("Admitted March 15, 2024.", EntityType.DATE, "March 15, 2024", ACCEPT),
    ("Dated 15 March 2024.", EntityType.DATE, "15 March 2024", ACCEPT),
    ("Form 3/15/2024 filed.", EntityType.DATE, "3/15/2024", ESCALATE),
    ("DOB: 3/15/1950.", EntityType.DATE, "3/15/1950", ACCEPT),
    ("Seen 2024/03/15 in clinic.", EntityType.DATE, "2024/03/15", ACCEPT),
    ("Seen 2024.03.15 in clinic.", EntityType.DATE, "2024.03.15", ACCEPT),
    ("Born 03.15.1950 in town.", EntityType.DATE, "03.15.1950", ACCEPT),
    ("Form 03.15.1950 filed.", EntityType.DATE, "03.15.1950", ESCALATE),
    ("Seen 15-Mar-2024 in clinic.", EntityType.DATE, "15-Mar-2024", ACCEPT),
    # day first with an ordinal, and a two-digit year after an apostrophe
    ("Dated 15th March 2024 by hand.", EntityType.DATE, "15th March 2024", ACCEPT),
    ("Dated 3rd of March 2024 by hand.", EntityType.DATE, "3rd of March 2024", ACCEPT),
    ("Dated 22nd Mar 2024 by hand.", EntityType.DATE, "22nd Mar 2024", ACCEPT),
    ("Dated Mar 15, '24 by hand.", EntityType.DATE, "Mar 15, '24", ACCEPT),
    ("Dated March 15th '24 by hand.", EntityType.DATE, "March 15th '24", ACCEPT),
    ("Dated 15 Mar '24 by hand.", EntityType.DATE, "15 Mar '24", ACCEPT),
    ("Dated 15th Mar \u201924 by hand.", EntityType.DATE, "15th Mar \u201924", ACCEPT),
    # --- dates: month and day, no year -------------------------------------
    ("Follow-up March 15 in clinic.", EntityType.DATE, "March 15", ESCALATE),
    ("Follow-up Mar 15th in clinic.", EntityType.DATE, "Mar 15th", ESCALATE),
    ("Follow-up 15 March in clinic.", EntityType.DATE, "15 March", ESCALATE),
    ("Follow-up 15th March in clinic.", EntityType.DATE, "15th March", ESCALATE),
    ("Follow-up 3rd of March in clinic.", EntityType.DATE, "3rd of March", ESCALATE),
    ("Seen on March 15 in clinic.", EntityType.DATE, "March 15", ACCEPT),
    ("Seen on 3/15 for follow-up.", EntityType.DATE, "3/15", ESCALATE),
    ("Since 3/15 no fever.", EntityType.DATE, "3/15", ESCALATE),
    ("DOB 2/29, per chart.", EntityType.DATE, "2/29", ESCALATE),
    ("From 3/15 to 3/20 inpatient.", EntityType.DATE, "3/15", ESCALATE),
    ("From 3/15 to 3/20 inpatient.", EntityType.DATE, "3/20", ESCALATE),
    # --- dates: month and year ---------------------------------------------
    ("Last seen March 2024.", EntityType.DATE, "March 2024", ACCEPT),
    ("Last seen Mar 2024.", EntityType.DATE, "Mar 2024", ACCEPT),
    ("Last checked Mar '24.", EntityType.DATE, "Mar '24", ACCEPT),
    ("Follow-up in May 2024.", EntityType.DATE, "May 2024", ACCEPT),
    ("follow-up in may 2024.", EntityType.DATE, "may 2024", ESCALATE),
    ("Last A1c 03/2024.", EntityType.DATE, "03/2024", ESCALATE),
    # --- ages over 89 ------------------------------------------------------
    ("A 92-year-old woman.", EntityType.DATE, "92-year-old", ACCEPT),
    ("She is 94 years old.", EntityType.DATE, "94 years old", ACCEPT),
    ("Male, 91 y/o, presents.", EntityType.DATE, "91 y/o", ACCEPT),
    ("A 92 yo man.", EntityType.DATE, "92 yo", ACCEPT),
    ("A 92 y.o. man.", EntityType.DATE, "92 y.o.", ACCEPT),
    ("A 94-yr-old man.", EntityType.DATE, "94-yr-old", ACCEPT),
    ("He is 93 yrs old.", EntityType.DATE, "93 yrs old", ACCEPT),
    ("He is 93 yrs.", EntityType.DATE, "93 yrs", ESCALATE),
    ("Age: 103.", EntityType.DATE, "Age: 103", ACCEPT),
    ("Aged 91 years at intake.", EntityType.DATE, "Aged 91 years", ACCEPT),
    # --- labeled IDs -------------------------------------------------------
    ("MRN: 4859302 admitted.", EntityType.MRN, "4859302", ACCEPT),
    ("MRN: 1234567890123456", EntityType.MRN, "1234567890123456", ACCEPT),
    ("MRN 1234 on file.", EntityType.MRN, "1234", ESCALATE),
    ("MRN#1234 on file.", EntityType.MRN, "1234", ESCALATE),
    ("Member ID: ABC12345.", EntityType.HEALTH_PLAN_ID, "ABC12345", ACCEPT),
    # a number sign before the value stays outside the span
    ("MRN: #QR-204418 on file.", EntityType.MRN, "QR-204418", ACCEPT),
    ("MRN #: 4859302 on file.", EntityType.MRN, "4859302", ACCEPT),
    ("Account: #9876543 on file.", EntityType.ACCOUNT_NUMBER, "9876543", ACCEPT),
    ("Member ID: #ABC12345.", EntityType.HEALTH_PLAN_ID, "ABC12345", ACCEPT),
    # medical record labels
    ("Medical record: K10447392 on file.", EntityType.MRN, "K10447392", ACCEPT),
    ("Medical record 104473-QR on file.", EntityType.MRN, "104473-QR", ACCEPT),
    ("Med rec #7704415 on file.", EntityType.MRN, "7704415", ACCEPT),
    ("Med. rec. no. 7704415 on file.", EntityType.MRN, "7704415", ACCEPT),
    ("Record number 7704415 on file.", EntityType.MRN, "7704415", ACCEPT),
    ("Chart no. 7704415 on file.", EntityType.MRN, "7704415", ACCEPT),
    ("Chart #QR-204418 on file.", EntityType.MRN, "QR-204418", ACCEPT),
    ("Patient ID: 7704415 on file.", EntityType.MRN, "7704415", ACCEPT),
    ("Patient number 7704415 on file.", EntityType.MRN, "7704415", ACCEPT),
    ("Pt ID #QR-204418 on file.", EntityType.MRN, "QR-204418", ACCEPT),
    ("MR# 7704415 on file.", EntityType.MRN, "7704415", ACCEPT),
    ("EMR number 7704415 on file.", EntityType.MRN, "7704415", ACCEPT),
    ("Hospital number: 7704415 on file.", EntityType.MRN, "7704415", ACCEPT),
    ("Unit No: 7704415 on file.", EntityType.MRN, "7704415", ACCEPT),
    # insurance and plan labels
    ("Insurance ID: QR-204418 on file.", EntityType.HEALTH_PLAN_ID, "QR-204418", ACCEPT),
    ("Insurance number 4410-2381 on file.", EntityType.HEALTH_PLAN_ID, "4410-2381", ACCEPT),
    ("Insurance plan #77120-K on file.", EntityType.HEALTH_PLAN_ID, "77120-K", ACCEPT),
    ("Ins. ID: 441023817 on file.", EntityType.HEALTH_PLAN_ID, "441023817", ACCEPT),
    ("Ins #QR-204418 on file.", EntityType.HEALTH_PLAN_ID, "QR-204418", ACCEPT),
    ("Health plan ID: QRT20441877.", EntityType.HEALTH_PLAN_ID, "QRT20441877", ACCEPT),
    (
        "Health insurance policy number: QRT20441877.",
        EntityType.HEALTH_PLAN_ID,
        "QRT20441877",
        ACCEPT,
    ),
    ("Medicare number 4410-2381-77 on file.", EntityType.HEALTH_PLAN_ID, "4410-2381-77", ACCEPT),
    ("Medicaid ID: 441023817.", EntityType.HEALTH_PLAN_ID, "441023817", ACCEPT),
    # no ID word: "insurance" may also name the carrier, so these are escalated
    ("Insurance: QR-204418 on file.", EntityType.HEALTH_PLAN_ID, "QR-204418", ESCALATE),
    ("Her insurance is QR-204418 now.", EntityType.HEALTH_PLAN_ID, "QR-204418", ESCALATE),
    ("Health plan: QRT20441877.", EntityType.HEALTH_PLAN_ID, "QRT20441877", ESCALATE),
    # encounter-level numbers and a bare "ID" label
    ("Encounter #20441877 closed.", EntityType.OTHER_UNIQUE_ID, "20441877", ACCEPT),
    ("Visit ID: V-2044187 closed.", EntityType.OTHER_UNIQUE_ID, "V-2044187", ACCEPT),
    ("Case number 2044-18772 closed.", EntityType.OTHER_UNIQUE_ID, "2044-18772", ACCEPT),
    ("Claim #: QR20441877 closed.", EntityType.OTHER_UNIQUE_ID, "QR20441877", ACCEPT),
    ("Ref. no. 20441877 closed.", EntityType.OTHER_UNIQUE_ID, "20441877", ACCEPT),
    ("Reference code: QR-20441 closed.", EntityType.OTHER_UNIQUE_ID, "QR-20441", ACCEPT),
    ("Authorization number: 20441877.", EntityType.OTHER_UNIQUE_ID, "20441877", ACCEPT),
    ("Order no. 20441877 closed.", EntityType.OTHER_UNIQUE_ID, "20441877", ACCEPT),
    ("CSN: 20441877 closed.", EntityType.OTHER_UNIQUE_ID, "20441877", ACCEPT),
    ("FIN 20441877 closed.", EntityType.OTHER_UNIQUE_ID, "20441877", ACCEPT),
    ("Filed (ID: 20441877) today.", EntityType.OTHER_UNIQUE_ID, "20441877", ESCALATE),
    ("Site ID #A-55210 noted.", EntityType.OTHER_UNIQUE_ID, "A-55210", ESCALATE),
    ("Sample ID#: QR-55210 noted.", EntityType.OTHER_UNIQUE_ID, "QR-55210", ESCALATE),
    # --- label-anchored names (always escalated) ---------------------------
    ("Patient: Alma Quimby", EntityType.NAME, "Alma Quimby", ESCALATE),
    ("Patient: Quimby, Alma", EntityType.NAME, "Quimby, Alma", ESCALATE),
    ("Patient: QUIMBY, Alma M.", EntityType.NAME, "QUIMBY, Alma M.", ESCALATE),
    ("Patient: Alma", EntityType.NAME, "Alma", ESCALATE),
    ("Patient: José García", EntityType.NAME, "José García", ESCALATE),
    ("Patient: Liam O'Neil", EntityType.NAME, "Liam O'Neil", ESCALATE),
    ("Patient: Anne-Marie Quimby", EntityType.NAME, "Anne-Marie Quimby", ESCALATE),
    ("Patient: Alma Quimby   DOB: 1950-03-15", EntityType.NAME, "Alma Quimby", ESCALATE),
    ("Patient: Alma Quimby DOB: 1950-03-15", EntityType.NAME, "Alma Quimby", ESCALATE),
    ("Patient: Alma Quimby\tMRN: 4859302", EntityType.NAME, "Alma Quimby", ESCALATE),
    ("﻿Patient: Alma Quimby\nPlan: rest", EntityType.NAME, "Alma Quimby", ESCALATE),
    ("Patient: Alma Quimby\r\nPlan: rest\r\n", EntityType.NAME, "Alma Quimby", ESCALATE),
    ("Referring clinician: L. Gilde, MD", EntityType.NAME, "L. Gilde", ESCALATE),
    # --- network / email ---------------------------------------------------
    ("See https://example.org/a.", EntityType.URL, "https://example.org/a", ACCEPT),
    ("See https://example.com/a?q=1, then", EntityType.URL, "https://example.com/a?q=1", ACCEPT),
    ("At www.example.com/about.", EntityType.URL, "www.example.com/about", ESCALATE),
    ("Host 192.0.2.14.", EntityType.IP_ADDRESS, "192.0.2.14", ACCEPT),
    ("Mail test@example.com.", EntityType.EMAIL, "test@example.com", ACCEPT),
]

#: ordinary clinical text that must come out of scrub() unchanged
NEGATIVES: list[str] = [
    "Percocet 5/325 1 tab q6h",  # dose
    "BP 120/80, HR 72",  # vitals
    "3/15 lesions biopsied",  # a count, no date word before it
    "Pain 3/10 at rest",  # score
    "Strength 5/5 bilaterally",
    "2/6 systolic murmur",
    "Take 1/2 tab daily",
    "Continue on 1/2 tab metoprolol",  # date word before, unit after
    "Reduced by 2/3",
    "Dose at 10:30 today",  # time
    "Na 135, K 4.1, Cr 1.2",  # labs
    "INR 2.5, goal 2-3",
    "Dilution 1:2000",
    "Reflexes 2+/4",
    "These 2 may interact",  # a count, then the verb
    "Seen in 2024 overall",  # a bare year is not PHI
    "Python 3.10.12 used",  # version, not a dotted date
    "Version 2023.1.2 build",
    "Order 1234567890",  # no NANP area code starts with 1
    "Epoch 1700000000",
    "Ref 5551234567",  # breaks the NANP exchange rule and has no phone word
    "Ref 12345678901",  # 11 digits: not a prefix match
    "+3 pitting edema",
    "Temp 98.6, GCS 15",
    "Feb 30 noted",  # not a calendar day
    "Filed 2024/02/30",
    "Patient: Female",
    "Patient: Stable",
    "Name: Lisinopril",  # a single word under a bare "Name:" label
    "Emergency contact: Mother",
    "Patient: reports pain Plan: rest",
    "Stopped 2.95 years ago",
    "A 45 yr old man",
    "Age: 89",
    "MRN 12 noted",  # too short to identify anyone
    # ID labels followed by prose, a count or a year, not by an identifier
    "Insurance plan changed in 2024",
    "Health plan 2024-2025 benefits reviewed",  # no ID word, no colon
    "Insurance is active through the employer",
    "Insurance: Medicare Part B",
    "Insurance covers 12 visits per year",
    "Ins: 70/30 mix, 20 units",  # insulin
    "Ins: QR-204418 on file",  # "ins" with no ID word is not a label
    "Member no longer covered",
    "HMO plan since 2019",
    "Visit number 3 of 6 completed",
    "Case no. 2 in the series",
    "Order #2 placed",
    "Order no changes to therapy",
    "Reference range 70-99 mg/dL",
    "Ref. no change from prior",
    "Chart no longer kept on paper",
    "Patient no longer takes aspirin",
    "A record number of 12345 patients enrolled",
    "Unit number 4 West",
    "MR angiography 2019 unremarkable",
    "EMR downtime 02:00-04:00",
    "ID: verified at the desk",
    "PMID: 34567890",  # "ID" inside a longer word
    "Paid: 12345 units",
    "FIN 2024 budget",
    # ordinals and month words that are not dates
    "The 2nd may be delayed",
    "Take the 2nd of 3 doses",
    "Used 2 of May's samples",
]
