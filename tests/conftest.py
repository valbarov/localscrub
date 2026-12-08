"""Shared fixtures.

Test data policy
----------------
Every identifier in this test suite is synthetic, drawn from ranges reserved
for documentation and testing:

- phone numbers: 555-01XX (reserved fictional range)
- emails/URLs: example.com / example.org (RFC 2606)
- IP addresses: 192.0.2.x, 198.51.100.x, 203.0.113.x (RFC 5737)
- card numbers: industry test numbers (e.g. 4111 1111 1111 1111)
- SSNs: the canonical invalid example 123-45-6789 and structurally
  invalid values for negative tests
- MRNs/accounts/plan IDs: invented values

No text from any clinical source, no names of real people. Ever.

Hypothesis profiles
-------------------
Property tests run the ``ci`` profile by default (a few hundred examples per
test, fast enough for every push). ``HYPOTHESIS_PROFILE=thorough`` runs
10,000 examples per test for a deliberate, slow search:

    HYPOTHESIS_PROFILE=thorough uv run pytest tests/test_merge_contract_property.py
"""

import os

from hypothesis import HealthCheck, settings

settings.register_profile(
    "ci",
    max_examples=200,
    # wall-clock deadlines flake on shared CI runners; perf has its own tests
    deadline=None,
    suppress_health_check=[HealthCheck.too_slow],
    print_blob=True,
)
settings.register_profile("thorough", settings.get_profile("ci"), max_examples=10_000)
settings.load_profile(os.environ.get("HYPOTHESIS_PROFILE", "ci"))
