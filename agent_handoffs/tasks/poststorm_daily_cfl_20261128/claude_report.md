Source reading is done; here is the diagnosis. Nothing was run or edited, and every step count below is arithmetic from the code plus your reported numbers, not observed behaviour.

## 1. Retry-budget defect and narrow remedy

**Defect.** `wet_day_action` starts every wet day cold at `dt_cap = max_dt_s` (`floating_event_daily_bridge.py:303`) and refuses when `retries > max_retries or dt * 0.5 < min_dt_s` (`:323`).

- With `max_dt_s=3600` and `max_retries=12`, the smallest dt it can ever try is 3600/2¹² = **0.87890625 s**, which is exactly your reported trial. The 13th rejection refuses.
- The declared floor `min_dt_s=1/1024` is dead configuration: it would permit 21 halvings (3600/2²¹ ≈ 0.00172 s), but the retry count stops the search about 900× above it.
- No smaller starting cap can reach the day. `Boundary` has no dt-cap field (`floating_event_lifecycle.py:104-120`), `day_runtime` builds a fresh `HydraulicState` (`:559-561`), and `:303` ignores `next_dt_cap_s` anyway.
- So one per-step retry counter is doing two jobs: the cold-start search across 4+ decades of dt, and ordinary per-step recovery. The first job is under-budgeted.

**Halvings actually needed.** "Factor 4.75" is ambiguous, so read `= {value} exceeds cfl_max` from the logged rejection text (`experimental_hydrology.py:351`):

| Reading of 4.75 | Allowable dt | Halvings from 3600 s | First accepted dt |
|---|---|---|---|
| CFL value 4.75 (ratio 9.5 to 0.5) | ≈ 0.0925 s | 16 | 0.0549 s |
| Ratio 4.75 to the limit | ≈ 0.185 s | 15 | 0.1099 s |

Your "allowable dt below 0.1 s" matches the first row.

**Narrow safe remedy (CFL and physics untouched; the router's rejection stays authoritative).**

- **Config only:** set `day_time.max_retries` to 21 in `coupling_controls.json`, so the floor rather than the count is the binding limit. Only its loader (`terrain_runner.py:283`) is in these sources. This gets past the first fragment but does not complete the day (section 2).
- **Small code correction:** make the two limits consistent at `:323`, for example let `min_dt_s` alone bound the cold first-fragment search and keep `max_retries` for later fragments.
- **Diagnostics:** report the last dt and which limit tripped, as `experimental_storm.py:268-274` already does.

**Secondary inefficiencies (controller only).**

- After an accepted-with-retries step the cap is set to dt, the next clean step doubles it, and the following attempt is rejected again (`:339-342`). In steady state that is about one rejection per two accepted steps, so roughly 1.5 evaluations per accepted fragment.
- Each rejection discards a full matrix/E/FSL evaluation, because the CFL is only checked in the router after the vertical stages (`floating_pond.py:708-725`).
- Binary dt levels run at 50–100% of the allowable dt (59% in both cases above).

## 2. Can more retries alone complete the day? No, by projection

- **Budget.** 86400 s in 50000 accepted fragments needs a mean dt of at least 1.728 s. The nearest binary level, 1.7578 s, uses 49152 steps, so the allowable dt would have to be about 1.76 s or more for essentially the whole day.
- **At the terminal depth.**

| First accepted dt | Accepted fragments for 86400 s | Evaluations incl. rejections | Day covered when the cap trips |
|---|---|---|---|
| 0.0549 s | ≈ 1.57 M (31× the cap) | ≈ 2.36 M | ≈ 46 min |
| 0.1099 s | ≈ 0.79 M (16× the cap) | ≈ 1.18 M | ≈ 92 min |

  The run would then end in `BridgeError` at `:311` with the whole candidate refused, after tens of thousands of wasted evaluations.
- **Depth dependence.** Allowable dt scales as h_f,max^(-1/2), using the global maximum face flow depth (`experimental_hydrology.py:816-817`). Reaching 1.76 s needs h_f,max to fall by about 360× (if allowable dt is 0.0925 s) or about 90× (if 0.185 s).
- **Which water counts.** Face depth is `max(eta_a, eta_b) - zmax`, and closed faces contribute 0 (`:669-682`). A single-cell pit whose water surface is below its sills costs nothing; a multi-cell pool or water above a sill governs the whole domain.
- **Drawdown projection.** If the governing depth falls linearly to zero over time T, the fragment count is about (2/3)·T/dt₀, before quantisation loss. Fitting under 50000 needs T of roughly 1.2–1.9 h for dt₀ = 0.0925 s, or about twice that for 0.185 s. After that dt regrows to 3600 s in about 16 clean steps and the rest of the day is cheap.

**Not proven.** The actual infiltration and E drawdown rate, whether depth reaches exactly zero or only thins, grid spacing, the true h_f,max, per-fragment CPU cost against the 2 h guard, and whether the vertical stages are qualified at 0.05 s fragments. None of these can be determined from these files without the arrays.

**Budget mismatch.** The native event is allowed 50000 steps per 1 s chunk (`terrain_runner.py:269-274`, `daily_triplet_cuda.py:321`). The day gets 50000 per 86400 s under the same CFL, so the day cap assumes a surface the terminal state does not have.

## 3. Existing mechanism for quiet retained-water days without wave-limited steps: none in these sources

- **Dry single-step day.** `floating_daily_action` (one 86400 s step) is reached only when `state.surface is None` (`floating_event_daily_bridge.py:232, 394-397`). The CPU `open_day` sets that only when `h0.max() == 0` exactly (`:126-131`). Using it with retained water would drop the surface, so it is not legitimate.
- **Wet day.** `wet_day_action` → `_FloatingSolver.step_day` → `_step` always calls the router (`floating_pond.py:718-725`). There is no router-free, quiescent-skip, subcycled or implicit variant.
- **`limiter="donor"`.** It addresses negative depth, not CFL, and is a documented dynamics change.
- **`cfl_max`.** Validation caps it at 0.5 (`experimental_hydrology.py:221`), which is already the value in use.
- **Native recession.** `_recession`/`_complete` use the same router and the same CFL with E exactly zero (`floating_pond.py:710`), and have already completed as "quiet with retained H".
- **Dry reset.** `PondEvent.finalize` is refused for a floating vertical (`floating_pond.py:25`).

**Not visible here.** `floating_daily`, `pond_event`, `floating_event_daily_bridge_cuda` and `experimental_cuda` are outside the supplied files. The run is on the CUDA backend, so its wet criterion is in `bc.open_day_cuda` and its router is `CudaSurfaceRouter`; I confirmed neither. The bridge docstring's "CUDA (refused)" (`:17`) is stale against the code.

## 4. Scientific choice versus routine correction

**Routine numeric/controller (no physics change):**

- Retry/floor consistency and the improved refusal message.
- Regrowth hysteresis to stop the alternating rejections.
- Seeding the first cap from an a-priori CFL estimate of the carried depth, with the router still verifying. This changes the step sequence and so the trajectory at truncation level, which `experimental_storm.py:17` treats as part of the state; it needs an equivalence check.
- A fail-fast projection after the first accepted dt, so a doomed day is refused in seconds.

**Resource-policy decision (yours):** raising `day_time.max_steps` to about 1–2 M and the CPU guard to match. It is physics-neutral but costs an estimated 1.2–2.4 M evaluations per wet day.

**Scientific choice (not to be made by a controller fix):**

- Which policy governs when ponded water is retained: your "daily hydrology/E/T/growth between events" or the accepted bridge's "wet fragments with native routing". They conflict in exactly this state.
- Any static-pond or depression-storage treatment, depth or flow threshold, or vertical-only day.
- Subcycling the router inside a longer vertical/E fragment, which changes the operator coupling.
- An implicit or diffusive surface scheme.
- Extending the E-free native recession until the surface is dry, which shifts when E applies and the clock.
- Anything touching `cfl_max`.

## Bounded CPU checks

1. **No run needed.** From the existing log, read the CFL value in the rejection text to settle 0.0925 s versus 0.185 s. From the saved terminal state, compute h_f,max and count the cells and faces that set it (multi-cell pool or sill).
2. **Seconds.** On a synthetic closed two-cell pool with the CPU router and the same `day_control`, reproduce the refusal at exactly 0.87890625 s after 13 rejections. Then confirm `max_retries=21` yields a first accepted dt of 3600/2^k with unchanged CFL acceptance.
3. **Minutes, hard-capped.** With `max_retries=21`, run the real first wet-day fragments to a fixed small cap (for example 2000 accepted steps, or 60–120 s of simulated time). Record accepted dt, the rejection ratio, max h_f versus time, drawdown rate, per-fragment CPU and the closure residual. Extrapolate with the (2/3)·T/dt₀ estimate. This is a cost measurement only, not a completion or physical-readiness result.
4. **Decision gate.** If the extrapolation exceeds the step or CPU budget, stop and take the section 4 policy question to a decision rather than tuning caps.


Correction source-only review 1110a5c1-cd02-4b8d-b5b9-e6cef81cef2a, 113.511s,exit0,reaped: ACCEPT.

## Verdict: ACCEPT (source-only; physical qualification pending)

No blocking findings. I read the six files in this directory and nothing else; nothing was run. The points below that depend on unseen code are marked as such.

### What the source shows

**`prepare_wet_budget_inputs.py`**
- **Only two values change.** It asserts `day_time` is exactly `{max_dt_s: 3600.0, min_dt_s: 0.0009765625, max_retries: 12, max_steps: 50000}` before mutating, then sets only `max_retries=30` and `max_steps=2_000_000`. Every other key in `coupling_controls.json` round-trips through load/dump with the same values; only the file's formatting may differ.
- **No other input file differs.** The parent manifest is validated against the pinned SHA `8502…d38b`, every listed file is copied into a fresh directory and re-hashed, and the script asserts `changed == ['coupling_controls.json']`. `plan/weather.csv` is additionally compared byte for byte.
- **Hashes are computed, not typed in.** The new controls hash, the builder hash and the new manifest hash are all taken from the written files, and the new directory is re-validated.
- **The upstream budget matches.** `native_test_wet_day.py:32` has `CTL = ExperimentalControl(max_dt_s=3600.0, min_dt_s=1/1024, max_retries=30, max_steps=2_000_000)`, identical to the corrected `day_time` in all four fields. That exact control runs a full 86400 s wet day at line 112.

**`run_integrated_wet_budget.py` against `previous_controller.py`**
- **Three lines differ:** the pinned UUID (line 11), `cache_origin` (line 17) and the authorization text (line 26). Everything else is identical.
- **Guards are unchanged:** CPU 7200/7220, wall 7320, RSS 3 GiB, driver memory 5 GiB, file size 64 MiB, 4 MiB log cap, no core dumps, process-group kill and reap.
- **Device 0 is pinned with no fallback.** The lock UUID must equal `GPU-5c8bd3d4-2885-82c6-a0f0-ad2b7f87b871`, and that UUID must show under 64 MiB used and 0% utilisation or the run aborts. GPU3 is never queried or touched.
- **The cache copy is limited to `cupy/` and `cuda/`** from the prior run's cache directory. The numba cache is created fresh.

**`prepare_runtime.py`**
- It pins the same UUID with logical ordinal 0.
- It asserts each source's commit and package SHA against the acceptance record, and the MAPLE/SYRUP/LEAF package SHAs against the `daily_terrain_cuda` constants.
- It then runs `rt.prepare` and `rt.verify` on the hash-pinned qualification.

**`cpu_wet_retry_probe.py`**
- **Setup matches the description:** a synthetic 3×4 flat closed pond at 0.1 m depth, saturation 0.9999, zero rain, with `max_dt_s=3600` and `min_dt_s=1/1024` as in production.
- **The inference is sound.** The 12-retry case must fail with "rejected 13 times" and "CFL"; the 30-retry case must fail with `max_steps = 1`. Because the 12-retry case shows CFL rejection comes before the step-count check, hitting the step limit at 30 implies the first fragment was accepted.
- **Parent head and clock are asserted unchanged** after each refusal.
- **`NUMBA_CACHE_DIR` is set to an owned directory before any numba import.**
- **The result does not overclaim:** it records `full_day_qualified=False` and `integrated_case_qualified=False`.

No routing, CFL, cadence, sub-cycling, quasi-static, vertical-only or implicit change appears in any of the files.

### Non-blocking notes

1. **Probe path differs from the failing path.** The parent failure was in `day_after_storm`; the probe exercises `br.wet_day_action`. The upstream `day_after_storm` call at `native_test_wet_day.py:156` passes no `day_control`. That `day_time` reaches the failing path rests on the MASY runner, which I did not see. The matching "13 rejections under 12 retries" signature is consistent with it, and a miss would fail closed at the same point as before.
2. **Retries stop being the binding limit.** If rejection halves the step, 3600 s falls below `min_dt_s` after about 22 halvings, so 30 retries never binds. The effective bounds become the unchanged `min_dt_s`, `max_steps` and the 7320 s wall. Two million steps over 86400 s needs a mean step of at least 0.043 s. If each fragment restarts cold at 3600 s, every accepted step also pays a dozen or more rejected attempts. Cost is unmeasured, and no completion claim for the 24 h wet day or the 8-day case is supported.
3. **The probe does not suppress bytecode.** It sets neither `sys.dont_write_bytecode` nor is `-B` visible. If the `syrup_candidate/tests/*` directories are writable, importing from them will write `__pycache__` there. This does not affect package SHAs or inputs; use `-I -B` or set the flag.
4. **The acceptance record is not pinned.** `four_source_code_acceptance.json` is read from the task directory and its hash recorded, but not compared with the previously accepted record's hash. Compare the receipt's `explicit_root_acceptance_sha256` with the prior runtime receipt.
5. **Not verifiable from these files:**
   - the 4 GiB pool limit, which is in neither controller;
   - the source and Native profile guards inside `rt.draft_qualification`, `rt.prepare` and `rt.verify`;
   - whether `validate_inputs` accepts the new `numerical_guard_correction` manifest key;
   - how the runtime maps the UUID to CUDA ordinal 0, since the controller sets no `CUDA_VISIBLE_DEVICES`, as before;
   - that the reviewed copies are byte-identical to the scripts that will run, since they resolve paths from their own location.
6. **Authorization wording.** The controller text says "previously authorized physicalGPU0". If the standing permission was for free devices generally rather than GPU0 by name, say so there.
7. **The probe reads the prior run's lock without a hash check** and asserts source location only for the bridge module. That is adequate for a synthetic reproduction.

### Proportional verification

- **After input preparation:** confirm `changed_input_files == ["coupling_controls.json"]` in the receipt, and diff old and new `coupling_controls.json` semantically to see exactly two leaves changed.
- **After runtime preparation:** compare commits, package SHAs and the acceptance hash with the prior runtime receipt.
- **CPU probe:** check both error strings in the result.
- **Integrated run:** treat the first accepted `day_after_storm` fragment and the measured steps and wall time per simulated hour as the actual evidence; qualification stays pending until then.


Final source/documentation review 5f2d3d44-bf64-4f20-b680-6239bc146a82,94.702s,exit0,reaped: ACCEPT. Physical audit remainsCodex-owned.

## Verdict: ACCEPT

No blocking factual issues found. This is a source-only read of the six files in the review directory: nothing was executed, and I did not open any payload, receipt, or file outside that directory. It does not establish science validation, and I verified nothing physically.

### What checks out

- **Arithmetic and internal consistency**
  - 240 s at 360 mm/h is 24 mm; with the 5 mm day that is 29 mm, matching the audit's `.029` rain check.
  - 3600 s halved 12 times is 0.87890625 s, consistent with 13 rejections under 12 allowed.
  - 8 × 86400 + 1201.55 = 692401.55 s, and 1201.55 = 240 + 960.55 + 2 × 0.5.
  - 23:33:25 to 01:30:41 is 7,036 s, matching 7,035.83 s (117.26 min).
  - The guards are exactly double the Nov 24 values (7,200 vs 3,600 CPU; 7,320 vs 3,660 wall), so "not the doubled CPU guard" is coherent.
  - Every hash, commit and UUID is well-formed (64/40 hex).
- **Agreement with Root findings**: wall time, exit and reaping, both peaks, water and sediment residuals and bounds, E/T, biomass, elapsed time, and five faces in one closure with zero exchange and time all match `root_verification_findings.md`.
- **Source identity**: the MAPLE, SYRUP and LEAF commits are identical in both readiness docs. MASY `3062000` is described as docs-only relative to `672fb2f`, consistent with Root's findings and the commit subject.
- **Numerical guard correction**: `prepare_wet_budget_inputs.py` asserts the prior `day_time` exactly, changes only `max_retries` to 30 and `max_steps` to 2,000,000, and asserts `coupling_controls.json` is the sole changed file with `weather.csv` byte-identical. The doc's "unchanged `max_dt_s`/`min_dt_s`" matches.
- **Nov 24 result preserved**: it is still the partial 6 mm run (2 accepted days, SIGXCPU, 60 + 629 = 689 s, 172,800.5 + 689 = 173,489.5). The new top line is additive and calls it "earlier, separate". I could not diff against git history, so this rests on reading the current text.
- **Approximations and limits are explicit**: dry-wind with no moisture suppression, the temporary outlet closure with the open SYRUP follow-up, no dry reset, no combined restart, no large/windowed/other-device/multi-year/science qualification, and diagnostics not being restart files. The audit asserts the matching flags.
- **Attribution**: the doc calls Claude's role "source-only" and attributes the physical audit to Codex, so there is no overclaim.

### Audit criteria versus doc wording (non-blocking)

1. The doc says "one weekly growth update"; `audit_integrated_240s.py:20` asserts only `>=1`. The count of 1 comes from the reported value, not the pass criterion.
2. `reduced_threshold_equality=True`, `accepted_days`, `winds` and `full_storms` are literals in the report. The last three are backed by asserts. Reduced-equality is only indirect: record 1 is not a full storm, there is exactly one full storm, and total rain is 29 mm.
3. Five faces and one closure are reported, not asserted. The audit asserts only that receipts are non-empty, changed, and zero exchange/time.
4. Source and device identities are echoed, not compared to expected values. The doc claims only "recorded compiled-runtime identity", which matches; Root's broader "sourceidentity" must rest on Root's own check.

### Root-owned confirmations (not checkable from these files)

- The GPU 0 UUID, lock SHA, input-manifest SHA, UTC timestamps and full MASY hash do not appear in the findings file.
- That the SYRUP `test_wet_day.py` CTL really contains 30 and 2,000,000: the script hashes that file but does not assert its contents.
- That the CPU probe recorded exactly "13 rejections" on a "closed-pond" fixture: the findings say only that it reproduced the refusal.
- That the pinned SYRUP link at `241c14f` actually contains the follow-up doc.
- That the published `prepare_wet_budget_inputs.py` is byte-identical to the copy whose hash is in `input_builder_sha256`.

### Optional wording

- Nov 28 doc, line 22: "the case started at 3,600 seconds" reads like a clock time; "the first trial timestep was 3,600 s" is clearer.
- Line 24 could mention the original `max_steps: 50000` alongside the 12 retries.
- The limits paragraph could state that the run used about 98% of the 7,200 s CPU guard, and that the original 6 mm storm case was never completed.
- `terrain_triplet_runner.md` has missing spaces ("one200um", "exact128x128crop", "exactly5mm", "and8days").
