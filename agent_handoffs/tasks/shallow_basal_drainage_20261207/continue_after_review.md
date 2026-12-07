# Continue the original authorized 5 cm experiment after source review

This task is NOT complete. The user asked for and authorized preparation AND a
GPU wind–water–wind run with tripled rainfall. All scientific choices are now
explicitly resolved: existing above-field-capacity gravity drainage beneath
positive cover; zero infiltration on exposed base; retain GPU1 fixed diffusion
coefficients (nominal equal-layer mapping, partial-layer equivalence not claimed).
No further human approval is needed for the agreed setup or ordinary fixes.

The source-only author hit the actual five-hour Claude limit: reset 11:50am
America/Los_Angeles on December 7, 2026. Root preserved the partial three-file
author edit, finished the native and wrapper implementation, and executed the
checks in verification.md. Exact source-only independent review is deferred to
19:52 UTC (reset plus two minutes) under one bounded waiter. Queue submission
does not mean delivery; write review_retry_callback_ack.json only when consumed.

## Inspect first

- Actual review_retry_state.json, review launcher stdout/stderr/launch/submitted
  files; do not infer acceptance from exit zero or a notification.
- Check current source freeze in candidate_source_freeze_02.json. Native SYRUP
  package digest is currently 8da2e9ad5d853fb2b25f578ac12d0f605f3c15d4ea7d0993c66d48f33b2dccbe.
  New paired_shallow_wtw_wind pins exactly it; old adapters retain old pins.
- Owning SYRUP writer tree: this task's syrup_worktree, branch
  integration/masy-shallow-basal-20261207, parent 14e3c3e.
- MASY writer tree: ../thin_bed_wtw_20261207/masy_worktree, branch
  integration/masy-thin-bed-wtw-20261207, parent 7ca7c62.
- Full 5 cm user transport HAS NOT STARTED. No production launch, autostart,
  GPU1 modification or model-restart instruction is implied by a review callback.

## Finish acceptance and execute

1. Independently assess review findings/diffs/callers. Fix ordinary defects and
   obtain any necessary bounded follow-up review; keep new native functionality
   in owning SYRUP, preserve legacy defaults/source locks, actual user inputs and
   unrelated dirty work. Native and wrapper source changes are small; tests and
   development capsules are not production locks.
2. Source checks pass as recorded: 22 new NumPy/Numba component controls; 12 real
   GPU0 comparisons; exact legacy parameter and array parity; owner/held-context
   regressions; wrapper/guard controls. Additional new native refresh/codec tests
   are recorded separately. One historical performance test requires an absent
   root_g0_c3_snapshot; do not fabricate it. Shared gravity files are unchanged.
3. Commit accepted files in BOTH isolated owning trees (no force push or main
   reset). If native source changes, recompute its real package digest and update
   ONLY the new wind adapter pin, never historical adapters. Preserve failed
   attempts. Do not claim full physical qualification from component tests.
4. Use prepare_runtime.py with the two exact current committed branch refs and a
   fresh runtime_01_LOCAL_ONLY destination. MAPLE remains configured cac231e and
   unused LEAF c4a096; actual original runtime/package/compiled-origin guards stay
   intact. Verify cold imports from the immutable lock.
5. Use the genuine public bootstrap for masy.paired_shallow_wtw_runner:main and
   short_input_ref_LOCAL_ONLY.json. Native small genesis already exists at
   short_initial_bed_01_LOCAL_ONLY/genesis (125 active cells, 8x16, uniform 5 cm,
   native unchanged-surface zero-clock initialization and two actual GPU clones).
   Run all THREE declared short events and physical recession, not a padded or
   truncated four-event profile. Retain detailed water diagnostics/checkpoints.
6. Fresh-process restart from after_02_water_1.json must execute only wind_2.
   Compare all 49 saved physical arrays across native_bed.npz and
   boundary_state.npz, bed/root/routing/config/dimension/head metadata, exact
   clocks and aggregate water/class accounting. Exclude only diagnostic movie
   counter as before. Confirm real positive basal drainage and no surface/soil
   reset. Reject an old/full-soil source/profile/input envelope.
7. Full inputs are ready at full_input_ref_LOCAL_ONLY.json (SHA ceab74640dedeb7b46f55bf447bdd03573109755142c6f5256227adc6cc588ef).
   They bind the already verified user5cm clock-zero bed from the parent task,
   2h west wind at u*=.8m/s in 5min blocks, ONE 600s storm at1080mm/h plus native
   recession, and 2h east wind. No plants; same periodic wind/closed surface links,
   native regional open_support/local FFT, fixed exterior downhill continuation
   and event-boundary uphill closure approximation, real water retained under
   dry-wind approximation. No fourth water event. Do not reuse final old beds.
8. Run genuine full-domain checkpoint-only GPU0 preflight and independently
   validate its source, initial surface/base/mask/5cm holdings, native partial
   capacities/config/matrix history and checkpoint restoration before production.
9. Freshly check physical GPU0 UUID GPU-5c8bd3d4-2885-82c6-a0f0-ad2b7f87b871 free.
   Launch the full user run under the unchanged real per-event supervisor via
   the accepted controls/supervisor_wtw.py adapter in the MASY tree. Pin vendor,
   adapter and all command inputs. Retain the genuine 40h PER EVENT production
   policy, original aggregate limits and full diagnostics/accepted-boundary
   restart capability. Freeze private guard config read-only before launch and
   verify model/guard/controller PID birth identities and physical GPU UUID.
   No native limit is completion. Do not use fixture policy for production.
10. Establish a verified read-only same-thread completion/failure watch for this
   new run; no auto-restarts, source migrations or changes to other scenarios.
   Publish accepted source branches normally and source-only task evidence,
   leaving actual terrain/forcing/NPZ/logs/results LOCAL_ONLY. Report the actual
   model launch and remaining scientific/computational limits honestly.

## Preserve the existing GPU1 campaign

The tripled-rain serial wind_1080 then null_1080 controller is independent at
../tripled_rain_pair_20261207. Original controller3001529/start146778117,
guard3018142/start147549979, model3018145/start147550021 on GPU1
GPU-b02858c1-29c3-9ea9-33b1-831c33f8cf75. Check actual state before reporting;
last root inspection found water1 rain complete and active recession, no guard
errors. Do not signal, restart, rebind or change those sources/controls. Its
existing controller remains sole dispatcher for null_1080.
