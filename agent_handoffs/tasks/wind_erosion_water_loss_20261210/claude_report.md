# Claude design review

Source-only design review returned CHANGES_REQUIRED after203.188s; exit0, genuine owned wait and reaping recorded. Session513a86ce-1227-4980-863c-1c2d3b986e8f. Packet and prompt SHA256 manifest are design_submitted.json. No datasets were submitted.

Reviewing the design against the supplied sources is finished; here is the result.

## Verdict: CHANGES_REQUIRED

The approved definition (top-slice loss at pre-wind moisture, loss first, then the existing capacity reconcile) fits the native frame and needs no new science. The design as written is under-specified at five points that would cause false refusals, a tautological closure, or a corrupted accepted head. All five are fixable inside the wind adapter plus a one-term ledger extension.

Not supplied, so not checked: `native_floating_soil.py` (`_geometry_changed`, `NativeReconcileReceipt`), `floating_wind_handoff.py`, `floating_event_refresh_cuda.py`, `floating_boundary_checkpoint_cuda.py`, `floating_held_context_cuda.py`, `floating_daily*.py`, the compact-profile reader and the MASY runner. Claims touching those are marked as assumptions.

## Required for correctness

**R1. The eroded set must come from depth, not from `changed`.**
- `_scatter_tiles` puts a column in `changed` only when the porous slabs, bottom flag or FC/SAT differ (`native_floating_soil_cuda.py:164-168`); a pure depth change lands only in `depth_changed` (`:165`).
- A full-depth profile (D stays ≥ H) that erodes is therefore never reconciled. Today its water is the parent's array by reference (`floating_wind_handoff_cuda.py:471`), with no receipt and no closure (`:487-489`).
- Define the loss set as E = {active, `newdepth < depth`}, computed from sealed `root.host_depth` versus the post-scatter `newdepth` (`:474-476`), and run the loss for all of E whether or not `changed` is empty.
- E is a subset of `dc`, so the existing rebuild guard at `:477` already fires.

**R2. The post-loss water must be a genuine intermediate state of the old column, used as the baseline for reconcile and closure.**
- `inventory_closure_cuda(..., check_unrefreshed=True)` compares every non-`changed` column bitwise against `old_state.water_m` (`native_floating_soil_cuda.py:274-282`). With `root.water_state` as baseline, every column in E but not in `changed` raises "an unrefreshed column's water changed".
- Smallest fix: mint `loss_state = fsl.floating_continued_state(root.column, W_loss, start)`. It is valid for the old column because W′ ≤ W and zero slots stay zero (`floating_soil_layers.py:728`).
- Pass `loss_state` instead of `root.water_state` at `floating_wind_handoff_cuda.py:480` and `:488`. No native function changes; `reconcile_selected_columns` only reads `old_state.water_m` and `.t_s` (`native_floating_soil_cuda.py:234,246`).
- `whole_before/after` then describe the capacity step only, which matches "separate closure".

**R3. The loss closure must be independent, not defined as the storage difference.**
- Reduce the per-cell loss depth over active cells to get `loss_m3`, then check `S(root.column, root.water_state) − S(root.column, loss_state) − loss_m3` against an FP64 bound (the `floating_storage_m3` query already used at `:283-284`).
- Also check that columns outside E are bitwise unchanged; the chunked check at `:277-282` with E as the mask does this.
- Add the loss bound to `led['bound_m3']` alongside `floating_wind_handoff_cuda.py:500`.
- When `changed` is empty and E is not, this is the only closure that exists.

**R4. Never write the loss in place, and admit its memory before allocating.**
- `water` at `floating_wind_handoff_cuda.py:471` is the accepted head's array. An in-place update would corrupt the parent, and the stage integrity hash at `:522` would then record the corruption as the expected content.
- Allocate a new `(L,N)` array. `floating_continued_state` makes a second private copy (`floating_soil_layers.py:756`), so the extra device need is 2·L·N·8 plus state-check scratch plus O(N) row temporaries.
- That is not in `estimate_cuda_memory` (`water_scatter_and_state: 2·L·N·8`, `native_floating_soil_cuda.py:89`). Add it to `extra_d` of the admission at `floating_wind_handoff_cuda.py:469`, and compute the loss only after that admission.
- Drop `W_loss` and `loss_state` before the candidate is minted; nothing of them belongs in `_Parts` (`:520-521`).

**R5. Use the native slot expressions bit for bit, and make full removal exactly zero.**
- Slot width must be `max(0, min(Dold, e[k+1]) − e[k])` (`floating_soil_layers.py:635`; device form at `native_floating_soil_cuda.py:213`), not `a_i + t_i`.
- Overlap is `max(0, min(r, min(Dold, e[k+1])) − e[k])`. Use `W′ = W − W·f` with f clipped to [0,1], and `W′ = 0` exactly where overlap ≥ width or width is 0.
- Restrict to active cells; inactive placeholders must stay bit for bit (`floating_soil_layers.py:35`).
- A per-layer loop with O(N) temporaries in the adapter is enough. Assumption: editing `floating_soil_layers.py` or the kernel source may change `_MODULE_SHA` (`floating_soil_layers.py:110`) and the kernel descriptor that restores compare exactly (`floating_event_lifecycle.py:696`), which would invalidate existing checkpoints and the GPU1 lock. Keep the loss out of those files.

**R6. The ledger term must be added at every balance site in the supplied sources, or the first event after a loss is refused.**
- Closed key set: add `wind_erosion_loss_m3` to `_LEDGER_OPTIONAL` (`floating_event_lifecycle.py:571`), otherwise `head_record` and restore refuse it (`:624`).
- Four formula sites:
  - `floating_event_lifecycle.py:296-298` (CPU close)
  - `floating_event_lifecycle.py:504-507` (day hand-back)
  - `floating_event_lifecycle.py:707-710` (`_balance_check`, used by the wind stage at `floating_wind_handoff_cuda.py:501` and the restores at `:800`, `:802`, `:983`)
  - `floating_event_lifecycle_cuda.py:204-206` (CUDA close)
- Subtract `led.get("wind_erosion_loss_m3", 0.0)` as the last term and add it to the `max(...)` scale. With the key absent this is bitwise identical (x − 0.0 = x; the max is unchanged) and the term count stays as is.
- Propagation is already exactly-once: every hop copies with `dict(ledger)` (`:286`, `:339`, `:458`, `:485`, `:887`).
- Assumption: `floating_boundary_checkpoint_cuda`, `floating_daily` and the bridge may carry their own closed key sets or formulas; they need the same audit.

**R7. The `preserve` receipt must be byte-identical; the `remove_net_erosion` receipt must be truthful.**
- Under `preserve`, add no receipt key and no ledger key; the receipt text feeds the integrity hash (`floating_wind_handoff_cuda.py:517,522`).
- Under `remove_net_erosion`, `wind_water_physics='none'` (`:511`) and the scope string "native selected capacity reconcile only" (`:515`) become false. Use a new receipt schema version that carries the policy, the number of eroded columns, `loss_m3`, and the loss residual and bound.
- Create the ledger key at the first `remove_net_erosion` handoff, even at 0.0.
- Do not put the policy in `WindContext.record()`: its key set is closed (`:581`, `:637`) and old context records would stop restoring.

## Definition points to pin (no code beyond a receipt field and tests)

- **Depth versus elevation.** r is the net decrease of the canonical mass-derived depth (`batch.canonical_depth_m`, `native_floating_soil_cuda.py:158`), not an elevation or mass difference. A composition-only swap at unchanged elevation is deliberately dirty (`floating_wind_handoff_cuda.py:10-11`) and can change D by a small amount of either sign; under this definition that counts as erosion or deposition. State it in the receipt and add an acceptance case comparing Σr·area with MAPLE's net eroded bulk volume on a fixed base. No threshold should be introduced.
- **Stale parent depth.** r attributes the whole of `host_depth → child depth` to wind. That is right only if `host_depth` is current for `parent.bed` on every column, which depends on the event refresh (not supplied).
- **Full-depth columns.** With D − r ≥ H the top slot keeps full width and simply dries by r/h₀, possibly below residual. That is a legal continued state (`floating_soil_layers.py:728`). If r > H the whole modelled inventory goes and the new profile starts at zero. Total loss is correct; the vertical distribution is biased dry at the top compared with a remap.
- **Thin columns.** The deepest porous slot shrinks while keeping its water, so the existing reconcile sends its excess to the surface (closed bottom, making the boundary `pending_recession`, `:497`) or to bottom export (`open_through_base`). This already happens under `preserve`; loss-first only reduces it. It is relevant for the 5 cm rerun, so report the three fluxes separately.
- **Restart idempotence.** A replay from a post-wind boundary has r = 0 because r comes from restored `host_depth`, so the unpersisted `_LAST` guard (`:433`, `:560-562`) is not what prevents reapplication. A policy flip across a restart is not detectable natively; that is MASY's hashed binding.

## Out of scope (redesign or unapproved science)

- Vertical remap or advection of surviving inventories.
- Resetting or adjusting J/I after loss; the adapter enforces J/I bit-exact (`floating_wind_handoff_cuda.py:490`).
- Water carried with sediment, deposit moisture, any surface-water change, erosion thresholds.

## Operational check before editing

`floating_soil_layers.py:110` hashes its own file at import. If the GPU1 job or its telemetry-recovery supervisor can re-import from this working tree, any in-place edit changes what it loads. Confirm GPU1 runs from a pinned snapshot, or do the work in a separate tree.

Final implementation review: ACCEPT SOURCE ONLY, session11126bb2-bd33-46ea-b504-6f9c75b1bb2e,272.706s,exit0/genuinewait. Exactsourcepacket/submissionreceipts retained. Actual final physical evidence is in verification.md; source-only review did not receive datasets. Fullreport: implementation_claude_report.md.
