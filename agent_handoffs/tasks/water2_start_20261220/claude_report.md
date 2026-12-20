Independent source-only review completed with no blockers. Review session9db89ca1-770e-4434-997a-69ae5bea7bf0; genuine exit0/reaping. The initial ordinary-permission attempt failed DNS before a review; the bounded network retry completed. Only the frozen source packet was supplied; actual terrain, forcing files, checkpoints, arrays, raw model logs and receipts stayed local.

**No correctness blockers.** The change is narrow and fails closed, and it doesn't touch orphan, replay, resource or source-custody controls. I read only the packet files and ran nothing.

**What I checked**
- **Diff scope** (`changes.patch`): the only behavioural change in `current/predecessor.py` is the new `verify_occurrence_chain` (`:119-142`), its call (`:175-177`), and dropping `role_after == 'boundary'` from the per-occurrence check (`:184`). Every other per-occurrence check is still there, unchanged:
  - quiet (`:184`), water closure (`:185-186`)
  - sediment closure and `mobile_kg == 0` (`:187-189`)
  - exact export sum (`:190-191`, `:198`)
  - exactly one storm, with 600 s of rainfall (`:192-196`)
  - lifecycle ledger and `water_reset` (`:199-201`)
  - terminal wind2 checkpoint and identity (`:202-210`)
  - guard, wait, reaping and policy (`completion_problems`), guard-pinned sources (`:153-155`) and the clock/resource checks.

  The return dict is unchanged, so `contract.py:110-113` and `controller.py:318-341` work as before.
- **Helper logic:**
  - A lone pending storm is refused: with one record, the last record must be `boundary`.
  - Every record before the last must be `pending_recession`, and every record must have `event_id == 'water_1'`.
  - The storm must come first; any later storm, or any other kind, is refused.
  - Clocks must be contiguous (compared by exact hex), never go backwards, and match the `Fraction` elapsed time.
  - The chain must start and end exactly on the accepted water1 event clocks.
  - `accepted_events[1]` is guaranteed to be `water_1`: `native_result_problems` (`reference/serial_controller.py:295-298`, with `EVENT_IDS` overridden at `predecessor.py:87`) checks the order before the helper runs.
  - The helper's `previous` is local, so the outer `previous` (the end of wind2, used at `:207`) is unaffected.
  - A NaN start can't slip through, because the `right >= left` check fails.
- **Callers:** `controller.py:295/318/346`, `spawn_guard.py:69` and the bootstrap check (`prepare_controller_bootstrap.py:73-74`) all call the same entry points with the same signatures. Nothing else in the packet reads `role_after` or occurrences. The singleton/consumed-launch marker, `idle()` before dispatch and again in `dispatch()`, the migration and preflight cold proofs, the owning-Popen monitor and the `finally` re-monitor are all unchanged. The controller sends no signals to the predecessor or to other jobs.
- **Tests** (`current/test_predecessor.py:89-142`): they cover acceptance of the real two-record shape, the single-boundary storm case (same as baseline) and a multi-recession chain. They also cover refusal of a lone pending storm, a wrong role in either position, a wrong event or kind, gaps, overlaps, time reversal, a wrong elapsed time, a wrong end clock, a wrong start clock, an empty list and `None`. The baseline tests are kept.

**Non-blocking notes (no change needed)**
1. **Exact match on real records.** The helper and the existing checks require the follow-up record's kind to be exactly `'recession'`, and the pending storm record must itself have `quiet.ready is True` and all-zero `mobile_kg`. I can't confirm the real payload's strings or values from the packet. If they differ, the result is `completion_refused`, not a false acceptance, so your planned real `verify_complete()` run settles it.
2. **One error type escapes `observe()`.** An `inf` clock hex would raise `OverflowError` in `Fraction(right)` (`:135`). `observe()` only catches `ValueError`, `KeyError` and `TypeError` (`:226`), so the controller would stop at `controller.py:352` before owning any guard. That fails closed, and the prefix loop at `:173` already has the same behaviour. Since the launch marker is already consumed by then, it would need a fresh task, but that only matters for malformed data.
3. **No end-to-end test.** No fixture runs `verify_complete()` all the way through the chain; the tests cover the helper alone. The planned real run covers this. A full fixture test would be optional.
4. **Bootstrap receipt says `verified=True` regardless of predecessor status.** The check-only receipt (`prepare_controller_bootstrap.py:75-79`) sets this whatever `predecessor_status` is. That's unchanged behaviour, but when you accept it, check that `predecessor_status == 'complete_verified'`, not just the `verified` flag.
