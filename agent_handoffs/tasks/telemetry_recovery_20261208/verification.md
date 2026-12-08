# Verification

Final accepted control SHA256:
`b144700857bdda248bc1ea162e63a9994c8b80fd263b6b97ae608d00a1e9a2af`.
Observer SHA256:
`52fd749362fc3ecc04fa90155e2276965d5b18400d3033b1fac394b8aff34535`.
Vendor supervisor remains
`aeed998fc663970adae5629cc4c4a684fef9042998bd523e998307cbd23903fa`.

Using the existing MAPLE interpreter with bytecode writes disabled:

```
/home/okin/MAPLE/.venv/bin/python -B agent_handoffs/tasks/telemetry_recovery_20261208/tests/test_recovery_guard.py
/home/okin/MAPLE/.venv/bin/python -B agent_handoffs/tasks/telemetry_recovery_20261208/observer/test_watch.py
```

17 guard tests passed in 4.358 seconds, including two real private CPU process
chains and six final error-path regressions. All children were reaped.
16 observer tests passed in 0.240 seconds. Raw results remain in
`final_guard_tests.*` and `final_observer_tests.*`.

Production handoff receipts are in `handoff_submission_LOCAL_ONLY.json` and the
per-case guard journals. Both existing models resumed at about 18:01:22 UTC;
process IDs and births were unchanged. Both current guard records report owner
phase, supervising status, no pause, no violations and no errors. Genuine
original parents remain stopped until their children actually exit. GPU1's
extra historical holder remains stopped as intended.

The read-only watchers are bound to each effective guard's exact PID, birth,
configuration hash, native source/input hashes and physical GPU UUID. Their
launch receipts and live-state verification remain local in this task.

These checks establish the bounded monitoring policy and continuation without
replaying native work. They do not establish either scenario's completion or
scientific validity. Native source locks, original resources, elapsed clocks,
accepted prefixes and historical pause evidence are preserved.
