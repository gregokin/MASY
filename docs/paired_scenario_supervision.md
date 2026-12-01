# Per-event allowance for the rotated paired scenarios

The December 1 experiment uses a 40-hour wall allowance for **each** scheduled
`wind_1`, `water_1`, `wind_2` and `water_2` event. Rain and all physical recession
share their water event's allowance. The next event starts at the preceding
accepted boundary-frame timestamp. Taking over supervision or writing progress
does not reset an event's budget. Explicit safeguard holds exclude paused wall
time; native simulation clocks remain unchanged.

The accepted external guard preserves a process in memory when a safeguard
fires. It checks CPU, host/device memory, logs, source/control identity and event
time. Driver queries have bounded cleanup. Only a hold caused by the pending CPU
limit amendment resumes automatically, after the actual kernel limits and all
other checks pass. Other holds remain incomplete for an explicit instruction.

Linux CPU time accumulates across events and threads. Its separate finite ceiling
is 160 CPU-hours per scenario, with a 600 CPU-second preservation margin. The
already-running worker inherited a 40-hour hard ceiling; raising it requires
administrator authentication. Until that amendment is observed, the guard holds
the same worker in memory before its old limit. The queued scenario receives
the new cumulative ceiling at launch.

The live handoff retains the original model PID, address space, GPU context,
source pair, inputs and physical state. Its original controller is deliberately
stopped until the worker exits, then resumed solely for genuine reaping. Its
historical launch/exit records stay intact; a separate effective-policy receipt
records the amendment. Do not manually continue or kill that stopped controller
while the model lives.

The replacement queue starts the null scenario only after complete native events,
verified model exit/reaping and effective guard acceptance, followed by a fresh
check of the selected GPU. It has no 40-hour deadline for the whole scenario. Comparison
and movie rendering retain their separate finite bounds.

Qualification is scoped to this control handoff. Ten real harmless CPU-process
fixtures, nine guard regressions and six queue checks passed; independent Claude
review accepted the source. Actual continuation was checked on the original
worker, with no model signal or restart. Physical scenario completion, sediment
comparison and movies are still pending. Retaining process memory depends on
the running host/process; this work supplies no persisted active-event restart.

Live identities, exact sources, review receipts, tests and current authoritative
state paths are in
[`per_event_supervision_20261201/orchestration_state.md`](../agent_handoffs/tasks/per_event_supervision_20261201/orchestration_state.md).
