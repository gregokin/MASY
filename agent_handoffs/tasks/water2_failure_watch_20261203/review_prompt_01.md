Independent SOURCE-ONLY review of the three files in cwd. Read current_prompt.md,
watch_water2.py and test_watch.py. Read/Glob/Grep only; no execution, shell,
other paths, agents or data access. Report only, edit nothing.

User requests continued checks of a long-running water2 simulation and a report
if it fails, including WHY. The model has its own accepted 40h per-event
supervisor; do not change it. This NEW read-only watch bridges failure/completion
to the SAME existing Codex conversation, not another task, via installed CLI:
`codex queue --thread UUID --message TEXT --resume`. Local --help confirms this
queues a follow-up and requests a background resume using the thread's model.
No model/solver/control/environment changes, no GPU use, no restarts, no actual
arrays/rawlogs sent to Claude. The notification prompt asks the existing agent
to inspect local evidence and explain a native error versus guard/resource/
process/observer failure. All runtime details in this source are metadata only.

Review correctness of outcome classification, exact PID birth matching, grace
for unexpected process disappearance, read errors, bounded42h life, atomic
records, singleton lock, same-thread notification and honest queue-success
semantics. Failure and alert files remain local. A native failure file may
precede guard reaping, so it may trigger promptly; agent must check current
process state and not falsely call it completed. On guard success, the agent
still independently verifies physical completion. No elapsed time, forcing,
physics, tolerances or active runtime files are modified. Tests execute the
real observer helpers and a harmless local notification stub; not model mocks.

Identify only concrete defects relevant to the requested bounded read-only
monitor. Do not expand scope to new schedulers, model retries or messaging to
others. Return ACCEPT or CHANGES REQUIRED with actionable findings. Codex owns
independent tests, real notification-route check and actual live-process checks;
you must not claim to have executed them. Notification API results are separate
from actual delivery, and the setup will record the actual queue response.
