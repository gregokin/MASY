# GPU telemetry recovery, 8 December 2026

The user authorized loosening the monitoring policy and continuing the two
preserved GPU model processes. A single failed NVIDIA monitoring query had
previously caused a permanent hold even though neither native model reported
an error. This change affects supervision only.

The accepted policy counts actual, uncached queries. Isolated failures are
retried. Three consecutive failures, or a monitoring outage reaching 30 seconds,
pause the model. A query already in flight remains bounded by the existing
10-second query timeout and two-second cleanup allowance. A monitoring-only
pause recovers automatically after two healthy readings at least one second
apart and a fresh successful check of process identities, source hashes,
resources and native diagnostics. A failed final query keeps the model paused.

Other holds remain sticky, including native errors, source changes, memory,
CPU, event time and log violations, or a user stop request. The existing limits
remain 40 hours per event, 160 hours aggregate CPU, 6 GiB model RSS and
11,136 MiB selected-device driver memory. All prior accepted events, active
time and pause intervals remain in the effective guard record.

The source-pinned adapter reuses the existing supervisor. It authenticates the
old holder, original model process and genuine parent that owns the model's
Popen handle before taking over. The historical holder is stopped while the
new guard supervises the same model. At exit the genuine original parent must
wait for its child; absence or a zombie alone cannot establish successful
reaping. On GPU1 the historical holder and genuine original parent differ.

Both original models resumed at approximately 18:01:22 UTC on 8 December:

| Device | Existing model | Continuing event | Effective guard |
| --- | --- | --- | --- |
| GPU0 | PID 3784006, birth 157665405 | 5 cm case, wind 1 | PID 3925742, birth 161209949 |
| GPU1 | PID 3018145, birth 147550021 | tripled-rain case, water 2 | PID 3925745, birth 161209967 |

No model was restarted, and no native source, input, forcing, physical state or
scientific choice changed. These are running, incomplete scenarios.

Each case has a separate read-only watch that tolerates recoverable telemetry
pauses and reports native failure, other holds, lost supervision or completion
evidence to the existing conversation. Completion still requires independent
verification of all native events, physical completion, exact source/input
identities and genuine original-parent reaping. The watchers cannot signal a
model or launch the pending null scenario.

The implementation and source-only review archive are under
`agent_handoffs/tasks/telemetry_recovery_20261208/`. Case configurations,
process receipts, evolving guard journals and watcher metadata remain local
under its `cases/gpu0/` and `cases/gpu1/` directories. Existing source locks and
historical receipts remain unchanged.

Claude accepted the final source review. Independent checks passed 17 guard
tests, including two actual private CPU process chains, and 16 observer tests.
This qualifies the supervision change; it is not a physical completion or
scientific validation claim for either scenario.
