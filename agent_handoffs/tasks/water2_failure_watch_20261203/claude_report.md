# review

**Verdict: CHANGES REQUIRED** — two small defects in the alert path can make the watch die silently exactly when it is needed. I only read the three files; nothing was executed.

## Blocking

**1. Local write failures kill the watcher with no notification** (`watch_water2.py:154`, `:162`, `:166`, `:113`)
- Every `write_json` call in `main` sits outside the `try`, so any `OSError` (disk full, quota, or a leftover `.{pid}.tmp` hitting the `"x"` open) exits with a traceback.
- A full disk is a plausible way for a long simulation to fail, and in that case the observer dies before `notify()` runs.
- If the alert write at `:162` fails, the follow-up is never queued, although queueing needs no local file.
- Fix: make state, alert and receipt writes best-effort (catch `OSError`, record it in the observation, unlink the stale tmp), and always attempt `notify()` once `kind` is set.

**2. `notify()` crashes if `notification.stdout` or `notification.stderr` already exists** (`watch_water2.py:96`)
- The `"x"` opens are outside the `try`, so `FileExistsError` propagates out of `main`.
- The alert is written, nothing is queued, no receipt exists, and `watch_state` still says `"watching"`.
- This triggers if the real route check is run through `notify()` in the real directory, or if the watcher is relaunched after an earlier alert.
- Fix: use per-alert names (for example with an `alert_id` prefix and pid) or open in append mode, and move the opens inside the handled region so a capture-file failure cannot prevent the queue attempt.

## Should fix

**3. Auxiliary reads mask the primary outcome** (`:74-79`, `:147-151`)
- One `try` covers all four files, so an unparseable `progress.json` or guard-state file (for example, truncated by the crash itself) turns a present `failure.json` or guard-exit record into `monitoring_error` after 90 s.
- Fix: read the terminal and failure files first and classify from them; treat progress and guard-state errors as an annotation only.

**4. A slow normal guard finalisation is labelled `process_lost`** (`:69-70`)
- Once the model has exited, the guard has 90 s to write its exit record even though it is still alive and working.
- If the guard's reap and finalisation can take longer than that, a normal completion is alerted as process loss and the watch ends.
- Fix: while the guard is alive and the model is gone, keep waiting under a longer bound, or emit a distinct kind such as `model_exited_guard_pending`.

**5. A timeout is recorded the same as a non-zero exit** (`:101-112`)
- After terminate/kill, the receipt has `exit_code=None, queue_succeeded=False`, yet the CLI may already have queued the message.
- Fix: add `timed_out: true` and report the status as `notification_outcome_unknown`, not `notification_failed`.

**6. One failed queue attempt ends the watch** (`:163-167`)
- A single non-zero exit from `codex queue` exits with code 2 and nobody is told.
- A few spaced retries of the same alert on a definite non-zero exit would be safe, because the `alert_id` acknowledgement already guards against duplicates. This stays within the one-alert design.

**7. The follow-up text does not carry the completion caveats** (`:85-90`)
- For `kind="completed"` it does not ask the agent to verify physical completion independently of the guard record.
- For `native_failure` it does not say the model or guard may still be running.
- You state both as intended behaviour; "Verify current process state" only implies them.

## Minor

- **`--once` state is misleading** (`:132`, `:154-157`): it writes `watch_state_LOCAL_ONLY.json` with `status="watching"` and the pid of a process that exits immediately. Use a `status="once"` value or do not write the file.
- **`--once` cannot run beside a live watcher** (`:127`): it takes the same lock, so it raises a raw `BlockingIOError`. Not overwriting the live state is the right outcome, but a clean "already running" exit would be clearer.
- **Wall bound may stretch** (`:122`): `time.monotonic()` may not advance during host suspend on WSL2, so the 42 h bound and grace periods are in awake time.

## Test gaps

`test_watch.py` covers `classify`, `alive`, the JSON helpers and the `notify` success and launch-failure paths. It does not exercise any of the `main` loop:
- accumulation and reset of `missing_since`;
- the read-error grace period leading to `monitoring_error`;
- wall expiry;
- lock contention;
- `--once` never notifying.

It also has no case for a non-zero exit, a timeout, or a pre-existing capture file (finding 2). The stub's `#!/usr/bin/python3` shebang assumes that path exists.

## Checked and found correct

- **PID birth matching**: the split after the last `)` is safe for process names containing spaces or parentheses, index 19 is the start time, and zombie or dead states count as not alive. PID reuse reads as not alive.
- **Classification precedence**: native failure, then guard record, then process loss. `completed` requires all three of `success`, `complete` and `model_exit_code == 0`.
- **Grace logic**: `missing_since` and `errors_since` accumulate and reset correctly.
- **Singleton lock**: the lock fd is not inherited by the queue child.
- **Notification**: the command targets the hard-coded thread with `--resume`, and the message carries only the kind, paths and alert id.
- **Honest semantics**: `queue_succeeded` reflects only the CLI exit code and makes no delivery claim.
- **Scope**: the watcher does not write to the run directory, signal the model or guard, or restart anything.

# review_fix

**Verdict: ACCEPT.** Both blocking defects and should-fix items 3–7 are resolved in the source, and I found no remaining blocking defect. This is a read-only review: I executed nothing and did not confirm your test results, the route probe or the live process.

## Earlier findings, as now implemented

| # | Finding | Status in source |
|---|---|---|
| 1 | Local write failures kill the watcher | Fixed. `best_effort_write` wraps every state, alert and receipt write (`watch_water2.py:60-65`, `:212`, `:220`, `:229`, `:156`), and `notify()` is reached regardless. Temp files are unique and unlinked in `finally` (`:44-57`). |
| 2 | Capture-file collision crashes `notify()` | Fixed. Names are per alert and attempt, opened in append mode, with a `DEVNULL` fallback (`:124-134`), and handles are closed in `finally`. |
| 3 | Auxiliary reads mask the primary outcome | Fixed. Each file is read independently (`:97-102`); only an unreadable primary record with no outcome enters the 90 s grace (`:196-199`). |
| 4 | Slow guard finalisation labelled `process_lost` | Fixed. `model_exited_guard_pending` is distinct from `process_lost` and `supervision_lost_model_still_alive` (`:84-87`). |
| 5 | Timeout recorded as failure | Fixed. `timed_out` gives `notification_outcome_unknown`, and the loop does not retry it (`:152`, `:223-224`). |
| 6 | One failed attempt ends the watch | Fixed. At most three spaced attempts on a definite failure, with the same `alert_id` (`:221-226`). |
| 7 | Follow-up text lacks the caveats | Fixed. All three sentences are present (`:113-114`). |
| Minor | `--once` state, lock contention, wall bound | Fixed. `--once` returns before any write (`:208-211`), contention is handled explicitly (`:171-175`), and both the monotonic and absolute-UTC bounds apply (`:206`). |

## Non-blocking observations

None of these requires a change before use.

- **A single failed heartbeat write ends the watch** (`:213-215`). Unlike read errors, it gets no 90 s grace, so one transient write error alerts `monitor_storage_error` and exits while the model may be fine. It is honest and not silent. Reusing the existing grace would be a small change, but not worth restarting an already-verified live watcher for.
- **`model_exited_guard_pending` ends the watch.** After that alert nobody polls for the guard's exit record, so the resumed agent must follow the outcome to its end itself. The prompt wording supports this.
- **The alert file may be stale or missing.** If the alert write fails, the follow-up still points at `alert_LOCAL_ONLY.json`. The message carries the kind and `alert_id`, so the agent can detect a mismatch; a clause saying "if the file is absent or its id differs, trust this message" would make that explicit.
- **An unreadable `failure.json` beside a successful guard record is reported as `completed`** (`:198`). `read_errors` is in the alert and the prompt requires independent verification, so it is not silent.
- **`launch_error` is misnamed in one case.** It is set to "capture unavailable" even when the queue succeeds (`:130`); the `status` field is still correct.
- **Test gaps remain.**
  - The real timeout branch in `notify()` (`:137-144`) is not executed, because the "unknown" subtest mocks `notify`.
  - Lock contention is not tested.
  - Accumulation of `missing_since` inside `main` is not tested.
  - The stub still assumes `/usr/bin/python3`.

## Limits on what the route probe shows

- **Resume on an idle thread is unverified.** The probe ran while the thread had an active writer, so it shows queueing (exit 0 and a message id), not the background resume. A real alert will most likely arrive when the thread is idle, and that path is what actually wakes the agent.
- **The resume worker's survival is unverified.** The watcher exits immediately after `notify()` returns. Whether the background resume process outlives it depends on how the CLI detaches and how the watcher was launched, which the source cannot show.

Until the acknowledgement for the queued probe is consumed, the supportable setup claim is that the watch is running and queueing works. It does not yet support a claim that the user will be notified.
