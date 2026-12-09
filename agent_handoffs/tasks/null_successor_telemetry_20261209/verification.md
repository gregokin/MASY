# Verification

Accepted native source lock: `47fc50b75dee91e479dee6cbaf6f0051876ca05fb817c409a8608b6a4f16d2c1`.
Null inputs: `73474c490e48bdb2ea96ab370c6a90717f1e7c467972651c66c000f424f5badf`.
The same native lock is used by the completed wind counterpart. Only operational
supervision and its predecessor gate changed; native model sources did not.

Using the existing `/home/okin/MAPLE/.venv/bin/python -B`:

- Seven fresh-spawn guard tests passed, including two real private CPU
  STOP/CONT cycles of the same child, pause-time exclusion and actual Popen wait.
- Two startup/final-native-error regressions passed.
- Eight synthetic predecessor/adapter checks passed.
- Twelve read-only observer checks passed.
- Actual production configuration passed the real vendor's strict parser and
  source/command scope checks with launch mocked; no GPU query or child existed
  during that check.

The retained initial fixture failure and malformed configuration attempt did
not launch a native model. Both were corrected and checked before production.

Genuine native checkpoint-only initialization: exit 0, reaped, 70.347 seconds;
no physical event executed, time zero, cursor zero, next event wind_1. Native
host validation: exit 0, reaped, 4.721 seconds. The accepted initial full-holder
digest, soil, domain, genesis and regional plane match the original comparison
landscape. All eight referenced checkpoint/validation artifacts were rehashed.

Per-event production limits remain 144000 seconds and the original memory,
CPU, file and log controls. Actual run guard and observer birth/source/config
receipts and host liveness checks remain local. Production and source
provenance must be read from those receipts, rather than inferred from this
source-only qualification record.
