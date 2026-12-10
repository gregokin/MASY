## Verdict: ACCEPT SOURCE ONLY

I found no confirmed blocker in the native helper, kernel, stage/adopt path, context persistence, ledger, wrapper or control adapters. Nothing here is physical acceptance. Three small corrections are recommended before the first CUDA run, and the remaining physical qualification is listed at the end.

This was a read-only review: nothing was run. Not in the packet, so taken on trust:
- `native_floating_soil*`, the compact-profile reader, `pond_checkpoint._canonical_identity`, `routing_cuda.COMPILE_OPTIONS`
- the shallow and current runners and the triplet runtime
- the short-restart verifier and the guard/observer tests

## What I checked and found correct

**Native loss helper and kernel (`floating_wind_water_loss.py`)**
- Slot width and overlap use the native expressions (`:152-153`); full removal writes exact zero (`:158`).
- Only eroded columns are written into a private copy (`:210`); the accepted state is only read.
- Loss is the sum of per-row debits (`:160`, `:237`), independent of the storage difference it is closed against (`:59-63`).
- Unselected columns are compared bitwise before the state is returned (`:229-235`).
- Indices are validated as sorted, unique, active and strictly eroded before the kernel runs (`:196-199`).

**Stage (`floating_wind_handoff_cuda.py`)**
- The eroded set comes from raw depth (`diff:283`), not from `changed`.
- The post-loss state on the old column feeds both the reconcile and the closure (`diff:291`, `:304`), so the unrefreshed-column check compares against the right baseline.
- Loss memory is added to the admission before any allocation (`diff:272-273`).
- The ledger gets the loss once and the lifecycle balance runs with it (`diff:316-319`).
- The reduced state is dropped before the candidate is minted (`diff:306-308`).
- Under `preserve` no new key, receipt field or epoch change is produced; every new branch is conditional on the policy or the ledger key.

**Policy binding**
- Stage refuses unless the keyword, the context and the parent ledger all agree (`diff:262`).
- The ledger key is the persistent witness: `record_soil_water_policy` rejects a preserve record with the key and a remove record without it, at stage, save check, image-meta check, precheck and restore.
- A flip across restart is refused at three levels: wrapper identity (`paired_restart.py:418`), native context (`:430`) and the native stage.

**Ledger**
- All four balance sites subtract the term only when the key is present, so legacy arithmetic is bit-identical.
- `_scalar_ledger` admits and validates it.

**Wrapper**
- MASY computes no water. It re-sums native per-wind `loss_m3` in accepted order and compares hex-exact with the native ledger at save, read, restore and report.
- Old families refuse the new keys (`diff:35-36`); old state key sets are unchanged.

**Controls**
- The three-event override is on the vendor's own module and is read at call time (`accepted_per_event_supervisor.py:586,595`).
- The guard refuses any config outside this task's paths, entry, device, environment and limits (`spawn_guard.py:63-69`).
- The observer overrides are read at call time (`accepted_fresh_observer.py:51-54`, `:112-117`) and it has no model, signal or dispatch path.
- Both peer-review corrections are present (`verify_preflight.py:27-31`, `:35-44`).

## Recommended small corrections (not blockers)

1. **Eroded-index order depends on an iterator I could not see.**
   - `remove_cuda` requires strictly increasing indices (`floating_wind_water_loss.py:197`).
   - The stage builds them from `dc`, which is concatenated in batch order (`native_floating_soil_cuda._scatter_tiles`).
   - If the compact reader ever yields batches out of order, every eroding wind boundary is refused. That fails closed, but it would stop `wind_1`.
   - Smallest fix: build the set from `dirty`, which is sorted by construction: `eroded = dirty[depth[dirty] > newdepth[dirty]]`. It is the same set.

2. **Production is gated on the qualification files' hashes, not on their verdict or binding.**
   - `spawn_guard.py:52-59` and `launch_production.py:30-36` pin `short_restart_verification_LOCAL_ONLY.json` and `full_preflight_verification_LOCAL_ONLY.json` by SHA only.
   - `launch_bound_case.py:76-82` checks `verified is True` and the lock/input binding only for whatever path `spec["preflight_proof"]` names. The short-restart record is never read.
   - `source_acceptance` commits are compared with the lock only in `launch_native_check.py:38-40`, not on the production path.
   - Smallest fix, in `launch_production.main`:
     - require `verified is True` on both pinned records;
     - require their `source_lock_sha256` to equal the spec's lock SHA;
     - require `spec["preflight_proof"]["path"]` to be the pinned preflight file;
     - repeat the accepted-commit comparison.

3. **Kernel arithmetic may not match the CPU oracle bit for bit in general.**
   - `w-w*f` (`floating_wind_water_loss.py:158`) can be contracted to a fused multiply-add by the compiler unless `COMPILE_OPTIONS` disables it.
   - The CUDA test uses dyadic values (`test_loss.py:189-192`), which are exact either way, so it cannot reveal this.
   - The result stays within the closure bound and is deterministic on the device. Either confirm contraction is off, or add one non-dyadic CUDA case with the expected tolerance stated.

Minor, no action needed for this run:
- `launch_native_check.py:48` is a dead check.
- `launch_native_check.py:132` sends a group signal after the child may already be reaped (theoretical pid reuse).
- `paired_restart.py:72` indexes the policy key without a typed refusal if it is missing.

## Unverified risk to watch at preflight

The restart identity now carries a nested record containing a boolean (`deposition_adds_water=False`, `paired_terrain_runner.py:diff:188`) and is passed to the native checkpoint as its identity (`paired_restart.py:419-420`). I could not see whether the native identity canonicaliser accepts booleans. If it does not, the clock-zero checkpoint save refuses; that would show up in the full preflight, not in production.

## Remaining physical qualification (exact)

1. Authentic source lock on the committed pair, with the native package digest equal to the pin `39b04d8a…` in `paired_shallow_wind_loss_wtw_wind.py:15`.
2. Short native three-event CUDA run under `remove_net_erosion` in which at least one wind has `n_eroded_columns > 0` and `loss_m3 > 0`. Otherwise the kernel, the non-zero ledger and its restore are not exercised before production. Check per wind:
   - loss residual within bound;
   - reconcile closure against the post-loss state;
   - lifecycle residual within bound;
   - surface leaves bitwise unchanged.
3. Fresh boundary restart from `after_02_water_1` (non-zero loss ledger), then `wind_2`. Final native arrays, ledger and receipts must equal the uninterrupted short run, and the wrapper total must equal the native ledger hex-exact.
4. A `preserve` short run on the same source showing receipts, ledger keys and arrays identical to the prior accepted shallow profile.
5. Full-domain clock-zero preflight and cold restore through `verify_preflight.py`: policy bound, zero ledger, arrays equal to the prior initial state.
6. Admission headroom at full domain with the extra loss memory, read from the receipt's `plan` fields.
7. A guard limit, pause or clean exit is not completion: all three events must be natively complete with the original child reaped and verified, before any reporting of `wind_erosion_loss_m3`.
