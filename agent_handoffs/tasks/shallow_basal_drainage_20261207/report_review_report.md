# Verdict: ACCEPT

The reporting correction for finding 1 is correct as written. This is a source-only reading of the report packet; I ran nothing.

## Inherited default preserves old outputs

- `paired_terrain_runner.py:727-732` returns the same six keys with the same expressions as the former inline dictionary:
  - `water_sediment` was `[float(v) for v in run.sediment_export_exact]`, which is what the method now computes;
  - the `native_ledger` argument is ignored.
- `paired_terrain_runner.py:1668` is the only call site. `native_lifecycle_ledger` beside it is unchanged.
- `CurrentRun` and `WtwRun` do not override the method, so every historical and full-soil profile emits the same `water.cumulative` as before.

## The new sum neither omits nor double-counts

- The two terms are disjoint in the native ledger:
  - `drainage_m3` accumulates only from the occurrence audit (`floating_event_lifecycle_cuda.py:196`), which already contains in-step basal drainage and in-event exchange exports.
  - `bottom_export_m3` accumulates only from the boundary refresh receipt at occurrence close (`:198`) and the wind handoff receipt (`floating_wind_handoff_cuda.py:499`).
- The native closure at `:204` subtracts exactly these two terms plus outlet export (evaporation and transpiration are zero in this bare profile). So `drainage + bottom_export` is the complete basal loss, each counted once.
- `ShallowWtwRun.water_cumulative` (`paired_shallow_wtw_runner.py:73-84`) reads both from the persisted ledger and adds them. It does not replay receipts, so restart cannot double-count.
- The exact-hex check against `self.drainage_m3` matches the equality already enforced at every accepted occurrence and at restore, so it will not refuse a legitimate run.
- The method is pure: no attribute, ledger or state is written. The test confirms it is repeatable and leaves the ledger unchanged.
- A missing ledger key raises `KeyError` rather than `PairedRunError`. That still fails loudly before `physical_result.json` is written, and the native ledger always creates both keys.

## Residual notes (non-blocking)

1. **Doc wording (low).** `paired_shallow_wtw_runner.md:30-31` says `geometry_change_bottom_export_m3` occurs "at terrain handoffs". It also includes the zero-time refresh at each water-occurrence close. Conversely, geometry-change exports during a water occurrence are inside `drainage_m3`. The total is right; only the labels are slightly narrower than the contents. Suggested wording: "at event-boundary refreshes and wind handoffs".

2. **Profile source hash (informational).** `paired_shallow_wtw_runner.py` and `paired_terrain_runner.py` changed, so their recorded hashes in `profile_sources`, `wrapper_sources` and the MASY source lock change. That is expected, but the MASY commit used for source locking must be the one containing this correction. The SYRUP package digest is unaffected.

3. **Test scope.** The new test is a synthetic check on a bare object, as you stated. It does not exercise a real lifecycle ledger or a restored run.
