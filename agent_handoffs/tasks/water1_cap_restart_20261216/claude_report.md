**Verdict: ACCEPT (source only).** I found no blocking defects in `current/*.py` against the baseline and dependencies. This covers the source only. The real binding JSON, the SHA pins, native preflight and any physical completion are not shown here, and Codex still has to check them separately.

## What I checked and found correct

**Cold launch chain** (`launch_bound_case.py:95-147`)
- All the baseline checks for the spec, lock, migration proof, checkpoint envelope, input pin and device are still there unchanged (lines 63-94).
- The new `execution_plan` has to match the spec's exact lock, inputs, checkpoint and entry, plus 72000 calls, 720000 s and the GPU0 UUID (97-100).
- Splice: the launcher removes only the exact last line, `sys.exit(worker_main(...))`, and refuses to run if that line isn't there (115-119). Everything before it stays: the authenticated head, the lock schema/profile check, the `CUDA_VISIBLE_DEVICES == lock device` check, and even the original import line (`triplet_current_terrain_runtime.py:21-28`).
- The helper's hash is checked again inside the cold process before it runs (122-131). Both the original and the actual bootstrap SHAs are recorded (144-145), so nothing pretends the original tail ran.

**Worker** (`budget_worker.py:93-131`)
- It follows `_worker_main` (`triplet_runtime.py:331-348`) step by step: lock `verify(current_refs=True)`, roster admission, `install_prefix`, the owning `verify_imports`, then `_check_import_sources` after the native import. It uses the real `_context` and calls `context.recheck()` and the int/None result check afterwards.
- Roster admission now happens before the imports, which is stricter than the original.
- `native_runner._main(args, context, run_type)` is exactly what `main()` calls (`paired_transport_balance_wtw_runner.py:59-66`).

**Override scope** (`budget_worker.py:78-89`)
- `water()` copies `seq = self.sequence` once at `paired_terrain_runner.py:1051`, and the loop at :1069 reads from that copy. So the temporary view affects only the call allowance.
- `finally` puts the original object back. Exceptions are re-raised, not hidden. Anything other than an exact 7200-call dict is refused before any native call.

**Restart identity is honest**
- `sequence_sha256` is computed once, at setup, from the original sequence (`paired_terrain_runner.py:1418`).
- On restart, `setup = restored_setup` (1527-1537), so the envelopes written by `save_restart` (1677/1710) hold the unstamped original setup and identity. The override is recorded only in launch-side receipts: the override file, the stamped `setup.json`, running progress, movie provenance (1670), `result.json` (1779) and the bootstrap record.
- This is acceptable because the cap only decides when the run stops, never how a call evolves.

**Guard** (`spawn_guard.py:30-37,56`)
- It still requires the vendor's unchanged `BASE_POLICY` before patching. The new limits are 720000 s per event (200 h) and 2880000/2880010 s aggregate CPU (800 h). RSS, device, log and file limits are unchanged.
- `build_config` looks up `PRODUCTION_POLICY`/`EVENT_IDS` when it is called (`supervisor.py:582-597`), so the patch takes effect.
- The wind1 projection is identical to the baseline.
- `require_previous_exit` (71-90) needs genuine `supervisor_popen_wait`, model 7336/106044 with exit code 1, the old checkpoint pin, and both old births gone.

**Watcher** (`watch.py:33-40`)
- The expiry is replaced only after the SHA check, and only if the old string appears exactly once.
- `LIMITS` matches the guard, and `policy_matches` reads it when called.
- The completion requirement (`terminal()`) is byte-identical to the baseline. It has no model actions.

**Cleanup** (`finish_failed_case.py`)
- It differs from the accepted baseline only in its constants.
- The `error_detail` it expects matches `PairedRunError.__str__` for the cap raised at `paired_terrain_runner.py:1111`. That text is unique to that line.
- The restore and finally logic is unchanged. It sends no TERM/KILL. The SIGKILL calls in the test only hit fixture-owned dummy processes.

## Non-blocking notes (no source change required)

1. **The disclosure is incomplete at the ends of a run.**
   - `failure()` (`paired_terrain_runner.py:792-835`) and the final `progress.json` written directly at :1806 don't include `execution_budget_override`.
   - A failure at the 72000 cap would produce exactly the same detail text as the old 7200 failure. Readers would need `event_calls` from the last progress or the override file to tell them apart.
   - `result.setup_sha256` (:1768) hashes the stamped `setup.json`, which won't match the setup stored in the envelopes. This is expected but should be documented.
2. **The parser's ceiling is skipped.** The override never passes through `max_event_calls*event_chunk_s ≤ 409600` (`paired_terrain_runner.py:420-424`). It holds only if `event_chunk_s ≤ 5.69 s` (the "7200 calls at 7200 s" description suggests 1 s). A one-line assert in `budget_worker.water` would make this explicit.
3. **Bypassed classes aren't in the packet.** `tiny.TinySoilWindLossWtwRun` and its parents aren't here. "Unchanged base `water()`" assumes none of them overrides `water()`. In the submitted files, :1046 is the only definition.

## Items for Codex to check against the real bindings

- **Spec and plan JSON:** the spec checkpoint must be `db9a2d…` (the migrated end-wind1 boundary), not the failed run's `05a1a8…`. `control_sources` must use the exact resolved path strings for `budget_worker.py`. The plan's `lock` must be exactly `{path, sha256}`. The guard config pins must include `budget_worker.py` and `execution_plan_LOCAL_ONLY.json`.
- **`event_chunk_s` in the pinned `scenario.csv`:** confirm it is ≤ 5.69 s (note 2).
- **Movie and diagnostics headroom:** water can now run 10× longer, but the movie budget is unchanged (`MOVIE_MAX_FRAMES=1024`, 2 GiB). `result.complete = movie_history_complete` (:1803), and the watcher requires both. Check the frame count from the movie interval × 72000 s. Also check detailed water-diagnostics growth against `RLIMIT_FSIZE` 2 GiB and `MIN_FREE_BYTES` 8 GiB. Hitting either limit would end in incompleteness that isn't a physics failure.
- **Not physics evidence:** the tests are CPU and custody checks only. Native preflight results and physical completion remain outside this acceptance.


---

Follow-up on admitted output budgets and one-second chunk:

**Verdict: ACCEPT.** I found nothing blocking in the change itself. There is one thing to confirm before launch (item 1 below), because the files that would settle it aren't in the packet.

**Scope:** I read only the packet: `current/` and `prior/` (`budget_worker.py` and its test) plus the six files in `dependencies/`. I ran nothing.

## The change, checked against what you asked for

1. **Chunk guard (`current/budget_worker.py:94-96`).** It refuses to start unless the original call limit is exactly the integer 7200 and `event_chunk_s` is a real float equal to 1.0. The check runs before any native call, and the test confirms nothing native is reached when it fails (`test_budget_worker.py:71-74`). An integer `1` or a value like 6.0 is refused, which is the safe direction. 72000 calls × 1.0 s = 72000 s, well under the 409600 s parser ceiling.
2. **Native errors still reach the caller.** `water()` keeps its `try/finally`: it only puts the original sequence back and never catches anything. `frame()` adds no exception handling, and `__init__` only sets an attribute after the parent constructor has finished. This matches the prior accepted behaviour.
3. **Movie frames are still checked one by one.** `frame()` only raises two limits to values the movie writer's own constructor already allows (≤2048 frames, ≤4 GiB; `sequential_movies.py:39-40`). Every per-frame check in `append` is untouched: the frame-count cap, the metadata fields and size, non-decreasing time, float64 finite shape, non-negative water, the disk-space check, the 4 MiB per-frame limit, and the hash/index/manifest records. `open_history` already reads up to 2048 frames (`sequential_movies.py:144`). After the first append, the manifest records 2048 and 4 GiB, so the change is visible in the output.
4. **Journal records are still checked one by one.** Only the total `max_bytes` changes. The 4 MiB record limit, the 128 MiB part size, append-only `xb` file opening, the latched-failure behaviour and native-exception logging are unchanged (`water_diagnostics.py:19-21, 60-94, 111-129`). The constructor has no upper limit on the total, so 16 GiB is allowed.
5. **The execution record lists every difference** (`budget_worker.py:38-44`): calls, wall time, movie frames and bytes, and journal bytes.

## 1. Confirm before launch (not a code defect)

The packet does not include `paired_transport_balance_wtw_runner`, `paired_current_runner` or `paired_terrain_runner`. Those are where the base class `TransportBalanceWtwRun`, `self.movie`, `frame()` and `self.water_debug` are actually defined. So from source alone I can't show that the two new hooks act on the real objects:

- **Journal (`budget_worker.py:64-65`).** The limit is raised only once, at the end of `__init__`. If the parent sets `water_debug = None` there and only creates the journal later (for example on the first call to `water()`), the 16 GiB setting silently never applies. The journal would then stop loudly at 4 GiB, while the execution record says 16 GiB. If the attribute doesn't exist at all, the run fails at start-up, which is safe.
- **Movie (`budget_worker.py:83-89`).** Raising the limits lazily covers a movie object created late. But it only works if every `SurfaceHistory.append` goes through `self.frame(...)`. If anything appends directly, the writer could hit "exhausted frame cap" at frame 1024, partway through water1.

Either miss fails loudly rather than corrupting anything, so it is not a safety problem. But it would defeat the point of this restart and leave the 16 GiB figure in the metadata untrue. Codex's binding check should confirm that `water_debug` is the `WaterDiagnostics` instance and exists by the end of `__init__`, and that `frame` is the only path that appends movie frames. An optional hardening step would close both: in `water()` and `frame()`, assert that `water_debug.max_bytes == 16 << 30` and that the movie limits are already raised before handing over to the parent.

## Not blocking

- **Movie bytes may run out before frames.** Frames can each be up to 4 MiB, so about 1278 of them could in the worst case exceed 4 GiB before reaching 2048 frames. If that happens it fails loudly. Typical compressed frame sizes should fit.
- **More journal parts.** 16 GiB in 128 MiB parts is up to 128 files (`.part0001`–`.part0127`). The 4-digit numbering handles that. Any watch, cleanup or archive tooling that assumed at most 32 parts would need checking, but that code is outside this packet.
- **Metadata when there's no movie or journal.** The record states the movie and journal limits even if `self.movie` or `self.water_debug` is `None`. Calling the movie and journal figures "allowed limits" would be more accurate than "effective".
- **Test gap.** The current tests cover the chunk refusal and the movie limits, but nothing covers the journal-budget hook.

This review makes no scientific or physical-completion claim.
