# Independent source-only reviews

Review01 timed out at300s and was genuinely reaped. Review02 found two verifier defects and no runtime blockers. Review03 independently accepted the additive corrected verifier and declared no remaining blockers. No actual input or saved simulation payload was submitted.

review02:
**Status: BLOCKED.** The blocker is narrow and is all in `controls/verify_check.py`, which writes the short-check evidence that production needs before it starts. I found no blocking defect in the run-time controls: `completion_policy.py`, `worker.py`, `launch_case.py`, `spawn_guard.py`, `owner.py` and `watch.py` all look sound. I ran nothing; this is a source-only review.

## Blocking defects

**B1. The short check publishes a restart claim it never checks.** `verify_check.py:121-128`
- In the `short` role, both runs go through the same `check_result()`. Then it compares clocks, per-event accounting and the water ledger, and writes `restart_from='after water1; null2/water2 only'`.
- Nothing shows the second run actually restarted from the first run's after-water_1 checkpoint. A fresh full run passes these checks, and so does a restart from the wrong checkpoint (after wind_1 or after wind_2), because a deterministic run gives identical results.
- So the "restart and no prefix replay" evidence the guard requires is not actually established.
- Fix: from the second run's `model/setup.json`, require `next_event_index == 2`, `earlier_events_reexecuted is False`, and `resumed_native_time_s_hex` equal to the first run's water_1 end time. Also require that the second run's sealed spec names the first run's `after_02_water_1` checkpoint path and sha.

**B2. The per-event completion-policy check can never run.** `verify_check.py:94-98`
- `occ.get('completion_policy')` looks for a key that the accepted water rows never contain. Those rows are built at `paired_terrain_runner.py:1183-1189`; the only place a `completion_policy` key appears is the failure-only diagnostic at `:973`.
- So `pol` is always `None` and the 100 µm / 200 µm check is skipped silently. Nothing in the GPU short run shows water_2 actually used 200 µm. The `null_comparison_completion` field in the result is the fixed table of limits, not a record of what each occurrence used.
- Fix: either check a field that is guaranteed to exist and fail if it's missing, or remove the check and say plainly that the evidence is the source review plus `test_policy.py` and `native_cpu_check.py`.

**Cost of fixing:** the restart identity includes `controller_plan_sha256` (`completion_policy.py:55-61`). If `verify_check.py` is one of the plan's `control_sources`, editing it changes the plan digest. Any short or preflight checkpoints made under the current plan would then fail the identity check, so qualification would need to be redone. It's better to fix this before qualification goes further.

## Verified as correct (no change needed)

- **Policy selection** (`completion_policy.py`):
  - The getter defaults to water_1 (100 µm). Only `water(event_id)` switches it, and the switch is removed in `finally`, including on exceptions.
  - All the inherited call paths agree with your design:
    - Everything that reads `self.completion` reaches the most-derived `NullPairRun` property.
    - Wind cleanup (`wind_event` → `recession` → `water('wind_N')`) uses water_1 (100 µm).
    - The checkpoint carrier factory (`paired_terrain_runner.py:1443-1447`) is only called outside `water()`, so it stays at 100 µm.
  - Overlapping calls are refused: `water` never calls itself.
  - `mask` (line 1408) and `context` (line 1397) are set before the `completion` assignment at line 1427, which runs on both the cold and restart paths.
  - The `completion_revision = None` fix covers the `progress()` call at line 1681 that happens before `_prepare`.
- **Wrong cursor or restart:**
  - The cursor check compares against `next_event_index`, which is restored from the checkpoint envelope (line 1500).
  - Restart identity includes the full per-event limit map and the plan sha, and is compared in full (`paired_restart.py:393, 501, 511`).
  - The preflight check's +1 `movie_frames` comparison effectively forces the second preflight run to be a real restore.
  - The deliberate wrong-identity tests cover the completion map.
- **Launch:**
  - The original cold authentication head is kept, and only the known tail is replaced.
  - The worker is hash-checked before it runs, and the native argument list must match the sealed spec.
- **Ownership chain:**
  - The owner starts the guard with `Popen`, the guard starts `launch_case` with `Popen`, and `launch_case` replaces itself with the model via `execve`, so the model keeps the guard-owned pid and start time.
  - The owner never sends the guard a signal. It publishes the guard's exit record before it waits on the watcher, which is the order the watcher's completion check needs.
- **Spawn guard:** the patch to `PRODUCTION_POLICY` takes effect because `build_config` looks the value up when called. The command, environment, GPU, event ids and paths are all checked exactly against the contract.

## Non-blocking limitations

1. `owner.py:72`: `watch_attempted` is set before `launch_watch()` runs. If launching the watcher fails once (for example, a read error), it is never retried and the run continues without notifications. The failure is recorded in the owner state.
2. `watch.py:81`: if the owner process dies and its exit record never appears, the watcher waits silently until the 1000 h expiry instead of alerting.
3. `watch.py:109-110` (`_pause_duration = 0`), plus `v.THREAD`, `v.OUTPUTS` and `recoverable_pause`, come from the base observer, which isn't in this packet. I couldn't check whether a long recoverable pause still raises an alert.
4. `spawn_guard.py:36-40`: the guard pins the dispatch, preflight, short and source proofs, but not `native_cpu_verification_LOCAL_ONLY.json`, even though the requirements list that check as a production precondition.
5. Small differences from the accepted references:
   - `worker.py` drops the fresh-empty bytecode-cache check from `budget_base.py:126`.
   - `spawn_guard.py:50` parses the config with `json.loads` instead of the stricter `r.strict_json`.
   - `owner.py` and `watch.py` import `contract` before its hash is checked.
6. Things I assumed but couldn't verify here:
   - `PondCompletionPolicy.validated()` returns the policy object itself (`completion_policy.py:30`); `test_policy.py` would catch it if not.
   - The default fields equal 1e-8 / 1e-6.
   - The `wind_receipt` field names in `verify_check.py:88-93` are correct. If they aren't, the check fails safely.

review03:
**No blocking findings remain.** I did this by reading the source only. I ran and changed nothing, and I can't verify any runtime results because none were supplied.

**B1: Resolved** (`controls/verify_check_v2.py:127-147`)
- **Checkpoint binding:** the second launch's spec is read from `launch_LOCAL_ONLY.json` and checked against its recorded sha. That spec must name exactly `first/model/restart/after_02_water_1.json` with the file's current sha. It must also have `run_dir == second`, `purpose == 'short'` and `checkpoint_only` false.
  - The file name matches the native naming in `paired_restart.py:465-466,493`: `after_{02}_{events[1]}` plus `.json`.
  - The directory matches the default `out/'restart'` at `paired_terrain_runner.py:1657`. `contract.native_args` never passes `--checkpoint-dir`.
- **Cursor, no replay and resumed clock:** the native code adds `resumed_native_time_s_hex`, `next_event_index` and `earlier_events_reexecuted` at the top level of the restored setup (`paired_terrain_runner.py:1578-1580`) and writes it to `out/setup.json` (`:1683`).
  - The cursor comes from the checkpoint envelope (`:1500`).
  - The event loop runs only `remaining_events(..., next_event_index)` (`:1733`), so `next_event_index == 2` is real evidence that the first two events were not run again.
  - The resumed clock is compared with the first run's `accepted_events[1].clocks.end_s_hex` (water_1). That key exists in the accepted rows (`:1748`).
- `earlier_events_reexecuted` is always written as False by the native code, so it proves nothing by itself. The cursor, the clock and the checkpoint binding do the real work.
- A fresh full run, or a restart from the after-wind_1 or after-wind_2 checkpoint, now fails this check.

**B2: Resolved** (`controls/verify_check_v2.py:98-103,148`)
- The check that could never run is gone. The script no longer claims a per-occurrence policy record exists.
- It now requires the sealed per-event map in the GPU result: water_1 100 µm, water_2 200 µm, and the mean. That map reaches `result.json` through `profile_record()` (`paired_terrain_runner.py:1819`, `completion_policy.py:63-66`).
- `policy_evidence` states the split honestly:
  - Which policy each event uses is established by the native CPU checks, the event-selection tests and the source review.
  - The GPU result proves only that the full map was bound.

**Watch assumptions (old item 3): Resolved** (`reference/accepted_readonly_watch.py`)
- `THREAD` (`:23`), `OUTPUTS` (10 entries, `:47-52`) and `recoverable_pause` (`:132-136`) all exist and match how `watch.py` uses them.
- Your `terminal` override, `validate_config`, `SCHEMA` and `callback_message` all take effect, because the base looks these names up in its module namespace at call time.
- A long recoverable pause sends no notification: your `terminal` returns `(None, None)` and `_pause_duration` is set to 0. This matches the base's stated design, where the guard still owns recovery. If the pause turns unrecoverable, the watch still raises `guard_hold`. Not blocking.

**Non-blocking notes (no change needed for acceptance):**
- `spawn_guard.py:36-40` still doesn't list `verify_check_v2.py`, the native CPU verification or the test receipt as required pins. They are enforced only if the sealed guard config includes them; the hash loop at `:20-21` checks every pin that is present. I couldn't see that config, so this rests on your statement.
- v2 doesn't cross-check `second/model/setup.json` against the second result's `setup_sha256` (`paired_terrain_runner.py:1808`). This would be a small tightening, not a gap in what B1 requires.
