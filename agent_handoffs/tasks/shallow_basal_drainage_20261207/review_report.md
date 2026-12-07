# Verdict: ACCEPT (source level only)

I found no confirmed correctness defect in the candidate SYRUP boundary extension, the MASY shallow profile, the wind source-pin adapter, the restart binding or the task helpers. This is a read-only review: I executed nothing, and I did not open every one of the ~450 packet files, only those on the paths named in the brief. Acceptance does not cover the gates still pending (source-pair qualification on the committed cold path, the public short 3-event run, the fresh restart comparison, the full-domain preflight).

## What I traced and found consistent

**Boundary selection and flags**
- `SYRUP/src/maple_syrup/floating_soil_layers.py:134-148` accepts `open_through_base` only for floating columns; `subsurface.py:408-411` still refuses it.
- The flag is `D > 0` in the new mode, and the legacy `(bottom == "open") & (depth > H)` expression is untouched. Preparation (`:429`) and host geometry views (`:592`) use the same helper.
- CUDA uses code 2 in the prepare kernel (`subsurface_cuda_floating.py:373`, `floating_soil_layers_cuda.py:230-248`), and device geometry views reuse that kernel with the parent's mode (`floating_soil_layers_cuda.py:378-379`).
- Numba takes the per-cell flag (`floating_soil_layers_numba.py:50,66`, `subsurface_numba.py:293-294,582`).
- `D == 0` stays closed on all three backends; matrix intake is zero where `h0 == 0` (`floating_matrix_infiltration.py:5-8`).

**Gravity and reconciliation**
- The step reuses the unchanged shared body (`subsurface.py:1139-1163`). A zero slot gives `w = 0 + carry; forward = w - 0`, so it stores exactly 0 and the carry reaches one `drain` term.
- `_reconcile_numpy` (`floating_soil_layers.py:1179-1221`), the Numba template (`subsurface_numba.py:555-591`) and the CUDA function (`subsurface_cuda_floating.py:254-303`) agree:
  - a cell with remaining cover exports once above the new field capacity;
  - a cell that becomes `D == 0` is closed, has zero deeper room, forwards nothing and returns its whole inventory to the surface.
- Capacities are `theta * h` everywhere (`_FloatingParams` `:663-666`, Numba `bind_floating` `:182-191`).

**Identity, equivalence, refresh, contexts, checkpoints**
- The mode string is in the column identity (`floating_soil_layers.py:511,605`) and the native config hash (`native_floating_soil.py:321`); legacy hash inputs are unchanged.
- Geometry equivalence handles the new mode on host and device (`native_floating_soil.py:1148-1151`, `floating_pond_cuda.py:252-255`). Event refresh and wind handoff go through the same predicate (`native_floating_soil_cuda.py:164`), and compact sub-columns are built with `config.bottom_drainage` (`:134`).
- Held contexts and boundary checkpoints validate against the floating vocabulary and rebuild from the stored mode, then compare the config hash (`floating_held_context.py:351,715-719`, `floating_boundary_checkpoint_cuda.py:481,1375-1381`).

**Accounting**
- In-event reconciliation export joins the occurrence drain once (`pond_event.py:1307-1309,1802`).
- Boundary refresh and wind-handoff export go to `bottom_export_m3` once (`floating_event_lifecycle_cuda.py:198`, `floating_wind_handoff_cuda.py:499`), and the lifecycle closure subtracts both.
- Parents are copied, not mutated (`floating_pond_cuda.py:303`, `native_floating_soil_cuda.py:234`).

**MASY profile**
- The shallow input schema requires exactly the approved `controls.soil` and the full three-event profile refuses it (`paired_terrain_runner.py:264-270`).
- The three-row schedule is unchanged, so the sequence digest is unchanged (`:411-417`).
- Old profiles keep both 0.3 m guards (`:702-721`). The shallow hooks only select the native option and check depth; there is no wrapper water debit or fake depth (`paired_shallow_wtw_runner.py:43-70`).
- The terminal wind still runs finalization, handoff and the capacity-return recession (`paired_terrain_runner.py:1156-1207`).

**Wind adapter**
- `paired_shallow_wtw_wind.py:15-38` changes only the SYRUP digest, keeps the current MAPLE pins and native profile, and inherits execution.
- `paired_current_wind.py:13` still carries the old digest; the exact-match test at `sequential_terrain_cuda.py:85-93` makes each adapter refuse the other's package.

**Restart**
- The identity binds source lock, input manifest, soil config hash, sequence digest, profile, input schema and soil policy (`paired_terrain_runner.py:1376-1394`).
- `paired_restart.py:191-213` refuses mixed families and a missing policy; cursors 0–3 validate; `read_restart` requires canonical identity equality (`:288`).

**Helpers and waiter**
- The waiter verifies the frozen manifests twice, launches one review limited to Read/Glob/Grep, queues one continuation and owns no model (`delayed_review.py:35-48,74-85`, `launch_claude.py:10,21`).
- The component check refuses a non-idle GPU0 and is bounded by wall, CPU, RSS and file size (`run_component_check.py:33-36,50,57-60,71-79`).

## Non-blocking findings

1. **Basal loss is split across two ledger keys (low–medium, reporting).**
   - Path: `paired_terrain_runner.py:1661` reports `drainage_m3` in `water.cumulative` but not `bottom_export_m3`; `paired_restart.py:354-357` cross-checks only rain, drainage and outlet export.
   - Trigger: any wind handoff or boundary refresh that thins a column holding water above its new field capacity. Under the old 0.3 m guards this was near zero; in the shallow profile it will be routine.
   - Effect: nothing is lost, because the value is in `native_lifecycle_ledger` (`:1664`), the handoff receipts and the native checkpoint. But total basal loss is `drainage_m3 + bottom_export_m3`, and anyone reading only `cumulative` will under-report it.

2. **Restart does not re-assert the shallow policy on the restored owner (low).**
   - Path: `paired_terrain_runner.py:1344-1347` calls `validate_initial_soil_depth` only on a fresh start.
   - Effect: a restored run relies on `soil_config_sha256` in the identity plus the native manifest hash. That is sufficient for honest files; a one-line check on `head.root.config.bottom_drainage` after restore would make it explicit.

3. **Stale "open only when D > H" comments (low, documentation).**
   - Path: `subsurface_numba.py:293`, `subsurface_cuda_floating.py:12`, `floating_pond_cuda.py:16`, `native_floating_soil.py:24,68-71,1138-1140`.
   - Effect: none on behaviour. Editing them changes the SYRUP package digest pinned at `paired_shallow_wtw_wind.py:15`, so defer or re-pin and rerun `check_pair_guard.py`.

4. **Redundant equivalence clause (informational).**
   - Path: `native_floating_soil.py:1150-1151`, `floating_pond_cuda.py:254-255`.
   - Because `e_0 = 0`, `D > 0` is the same as `h_0 > 0`, which the slab comparison already covers. Harmless.

5. **Waiter robustness (low).**
   - `delayed_review.py:82` waits 1260 s, while the launcher's worst case is about 30 s of help probe, manifest hashing, 1200 s and 5 s of kill grace. On timeout the launcher is left running, though it bounds itself.
   - `delayed_review.py:54` opens the callback logs exclusively, so if the first `queue` call fails after creating them, the failure-path `queue` (`:89-94`) cannot run and no continuation is sent; only the state file records it.
   - `launch_claude.py:16-20` overwrites the help and submitted receipts before failing at `:26` if invoked twice for the same role.

6. **`prepare_runtime.py:29` sets `status = "qualified"` unconditionally (low, process).**
   - It launches no model, but it does not check an acceptance receipt or that the refs are the reviewed commits. Run it only after commit and source-pair qualification.

7. **"Initially 5 cm" is not enforced by the profile (informational).**
   - `paired_shallow_wtw_runner.py:56-61` admits any finite non-negative depth. The 5 cm cover is a property of the genesis bed. Columns at `D >= H` drain in this profile where the legacy one did not, as documented.

## Unverified (not defects)

- **Digest:** I cannot hash the packet, so `8da2e9ad…` matching this SYRUP tree rests on Codex's `check_pair_guard.py`.
- **Legacy bit-identity:** by reading, legacy flags, identities and config hashes are unchanged. The CUDA prepare kernel argument changed from Boolean to a code, so compiled-source provenance changes, as the doc states. The "exact default parity" claim is Codex's.
- **CUDA coverage:** `component_cuda_check.py` exercises step, full reconcile and matrix intake on device. It does not exercise selected reconcile, pond after-exchange, event refresh, wind handoff or checkpoint save/load in the new mode.
- **Coupled restart:** the after-water_1 restart running only wind_2 with the prefix counted once is consistent in the wrapper logic, but there is no native coupled evidence yet (acknowledged as pending).
- **Performance:**
  - Per-step in-event reconciliation now runs on every touched column whose depth changed (`floating_pond_cuda.py:311-320`), using small packet reads only.
  - Wind handoff builds two compact columns with cold hash streams per 64-cell batch (`native_floating_soil_cuda.py:239-256`), about 1,560 batches at 100,000 cells.
  - Both are bounded with no bulk transfers, but unmeasured; the full-domain preflight should time them.
- **Science consequences of the approved choices:**
  - Water above field capacity leaves within one step, so basal flux is effectively limited by matrix intake rather than a drainage timescale.
  - Thinning cover exports at zero time.
  - A 5 cm cover has one porous layer, so the fixed diffusion coefficients are inactive until deposition makes layer 1 porous.
- **Claude CLI flags** in `launch_claude.py:21` could not be checked against the installed version.
