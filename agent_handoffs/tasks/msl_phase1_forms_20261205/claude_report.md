# Claude report and receipts

Implementation01: no code edits, restricted prompt-location error; preserved. Implementation02 completed with source-only Read/Write/Edit/Glob/Grep and OS exit0/reaped receipt, session44416ea2-e517-4307-a120-99d13ff49f40. Implementation03 completed its final stream and saved report; its CLI PID2817410 was verified gone in host process space. The tool supervisor returned143 before an OS exit/reaping receipt was saved; this gap is recorded in implementation03/completion_observation.json, not reported as exit0. All raw stdout/stderr, exact commands/sessions/PID/birth and source snapshots remain local.

Reports: candidate/claude_implementation_report.md and candidate/claude_correction_report.md. They correctly state no execution by Claude. Codex ran actual tests and browser checks. Native reference Python/TOML and GUI source/design files only were shared; no actual saved simulation, user case, terrain/forcing payload or browser screenshot was submitted.

Independent review chain:
- source01 session5e2dc694-b1b0-4e58-8717-b9c6f1d054d2: REQUEST_CHANGES F1–F9, exit0/reaped.
- source02 session21d1458e-adc9-40c5-819a-3494e1d72f58: earlier corrections verified, REQUEST_CHANGES R1 row-index typing race, exit0/reaped.
- source03 session69a2081e-4f5d-45a2-a456-705f98736029: R1 inert/guards and short-list pager fix verified, REQUEST_CHANGES R2 numeric JSON guard comparison, exit0/reaped.
- source04 session7f944be4-f08d-4dc5-9f18-c2634027b0b4: ACCEPT R2 code, conditional on actual HTTP test passing. The reviewer correctly identified the incomplete HTTP fixture; Codex added required model.yaml/wind.yaml and verified4HTTPtests pass. Final implementation matches the accepted source, with this test-only fixture correction.

Each packet has exact submitted content hashes and allowed tools, separate stdout/stderr and supervisor/exit records. Reviewers ran no code and made no physics or acceptance claims beyond their source scope.
