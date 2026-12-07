**Verdict: not ACCEPT — one blocking finding.** Everything else I traced is compatible with the native and supervisor sources in the packet. Nothing was executed; this is from reading only, and I read `test_pipeline.py` in full only to line 790 (test names and a few greps beyond that).

## Blocking finding

**B1. A failed or crashed model is reported to the thread as a "hold, memory preserved, not failed".**

- **Where:** `pipeline.py:915-916` (hold branch of `require_complete`, checked before the guard/native groups), fed by `case_io.py:664-666` (`guard_hold_reason` treats any non-empty `violations` as a hold), with the wording at `pipeline.py:833-837`.
- **Trigger:** the model exits before all four events are accepted (native exception, segfault, OOM kill, RLIMIT). The unchanged supervisor then adds the violation `final_event_clock_unresolved` in `_finalize` (`reference/supervisor.py:1511-1519`) and writes an exit receipt with `violations=[…]`, `held_at_exit=False`, `model_exit_code≠0`.
- **Effect:** the pipeline stops with `<name>_guard_exit_records_hold_or_violation` and queues the hold text: "A held model is incomplete, not failed and not finished; its memory is preserved by its guard". The model has in fact exited and been reaped.
- **Reach:** stage 1 always takes this path for such a failure, because `classify_current` returns `"receipt"` before it looks at `failure.json` (`pipeline.py:711-714`). For the two new cases it happens whenever the guard exits before the observer sees `failure.json`, and always for crashes that write no `failure.json`.
- **Safety:** nothing further is dispatched and nothing is signalled. The defect is the wrong outcome class and wrong instruction in the callback.
- **Why the tests miss it:** the stand-in guard's failure receipt keeps `violations=[]` (`test_pipeline.py:167-169`), which the real supervisor does not emit for an early exit.
- **Disposition:**
  - Classify every terminal exit receipt as failed/incomplete (`_guard_receipt_not_accepted` or `_native_result_not_accepted`), carrying the violation reasons in the detail. A spawn-mode exit receipt only exists after the model process has exited.
  - Keep the hold wording for the live-state path only (`*_held_by_guard`).
  - Add a regression whose failure receipt carries `violations=[{reason: "final_event_clock_unresolved"}]` and a non-zero exit code, for both the current run and a new case.

## Checked and compatible

- **Native checkpoint and bootstrap calls:** `launch()` matches the old launcher's arguments, entrypoint and `bootstrap_spec` call. `validate_checkpoint` matches the old validator's `read_restart` / `canonical` / `read_accepted_boundary_manifest` usage. The `checkpoint_only.json`, `progress.json` and `setup.json` keys match what the runner writes, including `wind_events` present and `wind_file` absent for the wind case.
- **Production from only the new initial checkpoint:** the envelope's `original` epoch is restored, so the result carries full-prefix accounting with epoch start zero. The production gate re-checks cursor 0, clock 0, no accepted events and empty wind/water receipts.
- **Supervisor spawn contract:** the guard-config key set, policy integers, `{run}` substitution and `expected_model_entry` (checked against the command only in spawn mode) all line up. The exit receipt and `launch.json` fields match every key the completion and event-clock gates read.
- **Predecessor proofs:** the proof key set matches what `write_proof` emits. The helper re-reads and re-hashes every bound receipt and checks both births gone, and the proof is written before case 2's first predecessor check.
- **Export accounting:** occurrence floats are converted exactly as the runner's lifetime ledger does. The cumulative is parsed from the `n/d` strings, and the storm, recession-cause, ordering and 600 s rain-end checks match `storm()`, `recession()` and `wind_event()`.
- **Exactly-once and read-only modes:** lease, armed receipt and exclusive dispatch/comparison/proof receipts hold. `--check-only` and `--once` take no lease and write, dispatch, signal and notify nothing.
- **Signals:** only preflight and validation helpers can be signalled; the guard role never is, and a running guard survives observer stop, expiry or cancellation in its own session.

## Non-blocking notes

1. **One-shot arming with a 48 h cap.** If the existing run needs more than `wait_limit_s` (at most 48 h) after arming, the observer expires and this task directory cannot be re-armed. Arm with that in mind.
2. **Case-id keyword collision.** `message()` matches `"held"`/`"hold"` anywhere in the kind, which includes the case id. Avoid such ids or match exact suffixes.
3. **`scenario.csv` first line.** `csv_rate_change_problems` refuses if line 1 is itself the `# water_intensity_mm_h=` control. The native parser allows any control order, so this fails closed at `--mode inputs`.
4. **Helper environment.** The pipeline starts preflight and validation with only `PATH`, `LC_ALL`, `PYTHONDONTWRITEBYTECODE` and `CUDA_VISIBLE_DEVICES`. Whether `runtime.verify`, `bootstrap_spec` and the `maple_syrup` import need more (for example `HOME`) is not visible in the packet; it will first be exercised by the runtime preflight and fails closed.
5. **Stdout carries values.** `--check-only` and `--once` print exact export values to local stdout. Keep that output local, since only the callbacks are paths-only.
