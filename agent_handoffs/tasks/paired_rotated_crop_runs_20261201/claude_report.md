## Native initialization source review

**Verdict:** I found no confirmed high or medium bugs in the reviewed source. Nothing was executed, and several things the description relies on are not visible from this directory, so they are listed as bindings for Root to check locally.

## What I could confirm

- **Worker diff:** `relax_cuda_worker.py` differs from `reference/previous_relax_cuda_worker.py` only in:
  - runtime activation;
  - the GPU UUID;
  - the hash-pinned helper path;
  - the SYRUP digest taken from the lock;
  - removal of `--small`;
  - the input-manifest hash check;
  - the DEM path and hash taken from `baseline.json`;
  - `run_name`;
  - the added memory admission and second device clone;
  - the manifest fields and the `manifest_v2.json` name.
- **Solve path:** the solve, save, load and digest path is otherwise identical to the reference. No tolerance or physics changes; `relaxation_cuda.py` still refuses anything but repose 34°, tolerance 1e-6, 10000 iterations, closed edges and periodic x/y.
- **Manifest vs `verify_genesis`:** the emitted manifest satisfies the schema, the root `native_cuda_already_committed is True`, and the contract (`cupy`, count 1, clock 0, `combined_restart False`). `artifacts` is enumerated before `manifest_v2.json` is written, so it holds exactly the five names, provided `save_state_snapshot` writes no sidecar file into `genesis/`.
- **Later `_prepare` checks:** `native_semantics.shape`, the reference elevation, the fixed-base and domain hashes, the fraction and `elevation_south_first` all derive from the same new case, so they are consistent by construction.
- **No old bed adopted:** the bed is compiled from the new ASC and must start at commit count 0, time 0, with no mobile state.
- **Source TIFF:** it is only read, and its hash is rechecked before and after.
- **Controller:** `owned_gpu.py` bounds `--wall-s` to 1..144000, so 3600 is admitted. The worker's hard-coded UUID fails closed in `policy.gate()` if the command file selects the other GPU.

## Low-severity and unverifiable items, most important first

1. **Wind rotation is not tied to the raster frame** (`prepare_cropped_case.py:29,39,55,61,80`).
   - **What is checked:** only the column norms of the affine. `angle` comes from `grid_y_azimuth_clockwise_from_north_deg` and is never related to `affine` or `local_basis_columns_world_xy`.
   - **Trigger:** the metadata's "grid y" means the row-increasing (downward) axis, the basis is left-handed relative to the raster, or the stored sign is negative. The case then compiles with every check passing but winds rotated by 180°, mirrored, or at +21.9°.
   - **Suggested asserts:** `angle == 21.919129966747576`; `basis.T @ affine[:2,:2]` equals `[[.25,0],[0,-.25]]` within tolerance; and `basis[:,1]` equals `(sin θ, cos θ)`.

2. **Wind and null blocks are synthesized, not derived from the accepted files** (`prepare_cropped_case.py:80-88`).
   - **What is unchecked:** the old `wind.yaml` and `null.yaml` are neither hash-checked nor read.
   - **Not proven:** the per-block 135/225 alternation and its starting direction, the three-key block schema, and the reading of 0.8 as `shear_velocity_m_s`.
   - **Suggested check:** load the old files and assert the new ones are equal except for `direction_deg`, with old directions exactly 135/225 in the same order.

3. **The record claims a frozen regional plane that this source never writes** (`prepare_cropped_case.py:107`).
   - **What happens:** `admission.compiled.regional_slope_result` is not saved or hashed, although the manifest says "frozen before avalanche".
   - **Consequence:** the runner needs `reference_regional_slope.npz` (`paired_terrain_runner.py:924`), so a later builder must produce it. Copying the old plane fails closed; a fresh recompile makes the comparison self-referential.
   - **Suggested fix:** save `regional_slope_result_to_arrays(...)` here and list its hash in `artifacts`.

4. **`numpy`, `tifffile` and `yaml` are imported before `activate()`** (`prepare_cropped_case.py:8-10`, `relax_cuda_worker.py:12-14`).
   - **Trigger:** `lock['sys_path_prefix']` supplies any of these packages. They are then already bound from the launching venv, outside the lock, and CuPy binds to that NumPy.
   - **Context:** the previous worker had the same order, so this only matters if the new prefix now carries providers.
   - **Suggested check:** record `numpy.__file__` and `cupy.__file__`.

5. **The trust root and provenance are thin.**
   - **Trust root:** `runtime_01/prepared.json` supplies both the lock path and its expected hash, with no external pin (`preprocessing_imports.py:11-15`).
   - **Commits:** nothing asserts the stated MAPLE, SYRUP or MASY commit ids.
   - **Manifest gaps:** `manifest_v2.json` omits the lock hash, the SYRUP digest, the helper hash, the hashes of `relaxation_cuda.py`, the worker and `preprocessing_imports.py`, and the input case manifest hash and identity.
   - **Controller coverage:** it hashes only `.py` files named on the command line.
   - **Old inputs:** the old `input_manifest.json` is self-attesting and not pinned.
   - **Unlisted files:** files under the frozen `source/src/masy` that the lock does not list are not rejected by `activate()`; this depends on `runtime.verify`, which I could not see.

6. **`nz` uses a new formula with zero headroom** (`prepare_cropped_case.py:70`). If the accepted case had margin above the highest surface, this removes it. Compare the old `nz` with `ceil((old_max − floor)/dz)`.

7. **The clone admission can refuse after a successful solve** (`relax_cuda_worker.py:125`). It re-adds the full avalanche `budget` and reads driver-free memory while the CuPy pool still holds the solve's blocks. This fails closed, but the solve is lost; calling `free_all_blocks()` first avoids it. Both clones also come from one in-memory host tree, not two disk loads.

8. **All gates are `assert` statements.** `-O` in the command, or `PYTHONOPTIMIZE` passed through the command file's `environment` (`owned_gpu.py:33`), disables every hash and equality check silently.

9. **`prepare_cropped_case.py` has no GPU binding of its own.** If native admission touches CUDA, run it with `CUDA_VISIBLE_DEVICES` set to the owned UUID or empty, so GPU 0 is not touched.

10. **Cosmetic:**
    - The controller's `scope` string describes scenario runs, not initialization.
    - `solve_elapsed_s` includes save and verify time.
    - The failure handler's `json.dumps` can mask the original exception.
    - Case YAMLs are re-dumped, not byte-copied.

## Not reviewable here

- `triplet_terrain_runtime.verify`, the lock's key layout, `native_case_profile`, `avalanche_initialization.py` and `baseline.json` are not in this directory.
- Whether `relaxation_cuda.py` is unchanged from the previous run could not be checked, since no earlier copy is in `reference/`.


## Initial serial launch review

**Verdict:** one high blocker, in `finish_pair.py`; the other diffs are as described, with three medium items for Root's acceptance step. I compared each file against its `reference/` baseline by reading the text, not by hash.

## Diffs confirmed

| File | Difference from baseline |
|---|---|
| `launch_locked_pair.py` | None. |
| `prepare_runtime.py` | Line 26 only: MASY ref is now `refs/heads/run/paired-rotated-crop-20261201`. |
| `finish_pair.py` | Lines 138–139 only: `28800→144000` and `28920→144120`. |
| `watch_wind_rate.py` | Line 65 only. |
| `prepare_pair_inputs.py` | Lines 10–11, 24–41 and 79–82: new roots, exit gate, soil source and provenance. |

## High

**H1. `finish_pair.py:20-21` still binds `runtime_02/prepared.json`, but this task uses runtime version 01.**
- **Trigger:** `prepare_runtime.py` defaults to `--version 01` and creates only `runtime_01/`. Line 24 then raises `FileNotFoundError` at import, when the coordinator starts.
- **Consequence:** the failure is outside the `try` at line 121, so no `stopped` record reaches `pair_pipeline_LOCAL_ONLY.json`. A runs on unobserved, and B, the comparison and the movies never happen.
- **If a `runtime_02` did exist:** the coordinator would hash-bind a runtime that neither scenario uses, and the real `runtime_01/prepared.json` would be unbound.
- **Fix:** change the entry to `runtime_01/prepared.json`.
- **Same line, unverified:** `full_null_command_02.json` must exist under exactly that name and pass `01` (or nothing) as `launch_locked_pair.py`'s third argument. The descriptors are not in cwd, and your note lists only `inputs_*_02` and `pair_inputs_02` as retained historical names.

## Medium

**M1. `prepare_pair_inputs.py:80-82` adds three provenance keys to a manifest still labelled `masy.paired_bare_inputs.v1`.**
- The new keys are `rotation_source_sha256`, `source_grid_directions_deg` and `local_directions_deg`.
- **Trigger:** if `masy.paired_terrain_runner` validates the provenance key set exactly, both scenarios refuse at launch. That fails closed, but only after freezing.
- The runner is outside cwd, so I could not check it; Root should confirm before freezing.
- The direction values are copied from `initial_inputs_LOCAL_ONLY/manifest.json` and never compared with the approved 113.08087003325242 / 203.08087003325244.

**M2. Several binding checks in `prepare_pair_inputs.py` are weaker than the baseline's.**
- **Genesis manifest (lines 26, 89):** its hash is now computed from the file itself, where the baseline compared it with an independent acceptance record. Line 89 only detects a change during the script's run. Nothing links `manifest_v2.json` to the `exit.json` that gates freezing, and the artifact count of five is not asserted.
- **Forcing files (lines 55-56):** the top-level `wind.yaml` and `null.yaml` are copied from `initial_inputs_LOCAL_ONLY/` with no hash check, although `case_source` is loaded and used for the six static case files. These files carry the 24×300 s and 12×600 s schedules.
- **Regional slope (line 59):** `processed/regional_slope.npz` is likewise copied unverified. Only this one file is copied; if "mapwind files" means anything beyond `wind.yaml`/`null.yaml`, it is not copied.
- **Soil preset (lines 35-39):** the preset and reference are checked against `input_manifest.json` in the same old directory, which is itself unpinned. Comparing that manifest with the `manifest_sha256` in the old task's `pair_inputs_02.json` would close the chain.
- **Schema assumption (line 34):** `case_source['artifacts'][...]` is compared as a bare hex string. If the entries are `{sha256, bytes}` dicts like the genesis manifest's, the assert fails closed.

**M3. The run ref pins the package, but B still depends on the live `/home/okin/MASY` working tree.**
- **Coordinator check (`finish_pair.py:23,46-49`):** `src/masy/sequential_movies.py` and the task helpers are re-hashed every second. A checkout or edit touching them during the roughly 80 h window makes `check()` raise and terminates B through `stop_nested_controller`, with no retry. This includes fixing H1 in place after the coordinator has started.
- **Launcher import (`launch_locked_pair.py:16-17`):** `triplet_terrain_runtime` is imported from the working tree when B launches, up to 40 h after A, and is not hash-bound.
- **Commit pin (`prepare_runtime.py`):** `846c301` is never asserted for the MASY ref; only the receipt-listed files are checked. A moved branch before sealing would be accepted if those files match.
- **Suggested handling:** freeze the working tree for the duration, or assert the commit.

## Low

- **`watch_wind_rate.py:65,72`:** the fix is incomplete. `exit.json` existence is evaluated three separate times; if it appears between line 65 and line 72, the loop breaks with the final file saying `monitor_running: true`. A signal stop or an exception also exits without a final write. Evaluating once into a local and writing once after the loop fixes both. This affects status only.
- **`finish_pair.py:123`:** A's `launch.json` is read once with no retry, so starting the coordinator before or during that write stops it. This is unchanged from the baseline.
- **A/B runtime mismatch is caught late:** A's controller hash and runtime lock are not compared with B's until `compare_pair.py:46`, after B's full run.
- **`prepare_pair_inputs.py:45`:** `root.mkdir()` means a failure partway through leaves `inputs_wind_02_LOCAL_ONLY` behind and a rerun refuses until it is removed.

## No findings

- **`owned_gpu.py`:** the 144000 s default and maximum, CPU soft/hard+10 limits, fresh-idle probe, cleanup, and the semantics of `reaped`, `exit_code` and `termination_reason` are consistent with both consumers.
- **Run-directory names:** `initial_bed_01`, `full_wind_01` and `full_null_01` are used consistently across the controller, coordinator, watcher and freezer.
- **Incomplete-state gates:** `complete()` runs for A before B launches and for B before comparison. `compare_pair.py` independently requires completion, closed budgets, the same genesis, lock and outlet identities, and zero periodic wind export. `render_pair.py` requires bitwise-equal initial surfaces.
- **A's deadline:** it is derived from A's launch receipt (`utc_start + wall_s + 120`).
- **B's caps:** 144000 s inner and 144120 s outer are coherent.


## Serial launcher correction review

**Verdict: no confirmed unresolved high or medium.** H1, M1, M2, M3 and the monitor race are each corrected in the source here. This is from reading the six scripts against `reference/`. `full_null_command_02.json`, `baseline.json`, `preprocessing_acceptance.json`, `compare_pair.py`, `owned_gpu.py`, `prepare_runtime.py` and `triplet_terrain_runtime` are not in cwd, so anything resting on them is taken from your statement.

## Prior items

| Item | Status | Evidence |
|---|---|---|
| **H1** | Resolved | `finish_pair.py:21` binds `runtime_01/prepared.json`. Lines 23-25 add `preprocessing_imports.py`, `baseline.json` and the frozen `source/src/masy/sequential_movies.py` from the locked MASY object; the live `ROOT/'src/...'` entry is gone. |
| **M1** | Resolved | `reference/paired_terrain_runner.py:186-188` allows `provenance` as an optional top-level key and never inspects its content. The freezer's file set, genesis dict, controls and `scenario.csv` all satisfy `validate_inputs` and `parse_sequence`; 24 blocks equals `MAX_WIND_BLOCKS`. |
| **M2** | Resolved | `prepare_pair_inputs.py:26-29` binds the genesis manifest and initial-case manifest to the acceptance record. Line 34 asserts the exact five artifact names, matching `GENESIS_ARTIFACTS`. Line 61 checks each forcing file, line 65 the regional plane, line 40 the old soil manifest against `baseline.json`. |
| **M3** | Resolved for launcher and renderer | `launch_locked_pair.py:16-19` and `render_pair.py:10-13` import only through `activate()`. That checks the lock against the baseline, the lock SHA, and every listed MASY file (regular, non-writable, size, SHA) before the first `masy` import, then calls `runtime.verify`. Neither file has a live `/home/okin/MASY/src` reference. |
| **Low monitor race** | Resolved | `watch_wind_rate.py:33` reads `exit.json` once, before the index, and reuses it at lines 68 and 75, so the final pass always includes rows written before exit. The `finally` at 78-81 marks `monitor_running` false on normal stop, signal or error. |

Other diffs are as described: the renderer changes only the import block and the two axis labels, and the launcher changes only lines 16-19.

## Residual lows (none block launch)

1. **Renderer environment (`render_pair.py:12`, unverified).** `activate()` now runs `runtime.verify` in the movies child, which gets the coordinator's environment plus `MPLCONFIGDIR` and no controller GPU binding. If `verify` needs `CUDA_VISIBLE_DEVICES` or a device probe, movies fail after both runs finish. Histories survive, so it is recoverable by hand. Root can settle it with one import-only `activate()` call in that exact environment.

2. **Import order in the renderer (`render_pair.py:8` vs `12`).** `numpy` loads before `activate()` prepends `lock['sys_path_prefix']`. If that prefix holds a site-packages, matplotlib could resolve from a different tree than numpy. The same import-only check covers this.

3. **Null case is first compiled on the new geometry when B starts.** `validate_inputs` does not exercise `_prepare`'s case admission or regional-plane comparison (`paired_terrain_runner.py:918-931`) with `case/wind.yaml` set to `null.yaml`. Any refusal there fails closed, but only after A's 40 h. A CPU-only admission of `inputs_null_02_LOCAL_ONLY/case` during Root's pre-launch checks would move it forward.

4. **Coordinator reads the lock unverified (`finish_pair.py:24`).** The lock JSON is parsed without checking `prepared['lock']['sha256']` or the baseline, and the lock file is not in `CODE`. This only decides which `sequential_movies.py` path is watched, since `activate()` re-verifies at use. Lines 24-26 also still sit outside the `try`, so a missing file there leaves no `stopped` record.

5. **Launcher still accepts `'02'` (`launch_locked_pair.py:12,21`).** `activate()` hard-codes `runtime_01`, and the launcher never asserts that its own `prepared['lock']` equals the activated one. This is safe while the descriptor passes `01`; restricting to `'01'` would make it structural.

6. **Unlisted files in the frozen source (`preprocessing_imports.py:21-28`).** Only lock-listed files are verified. A stale `__pycache__/*.pyc` or stray module under `source/src/masy` would go undetected, and `-B` stops writing bytecode but not reading it. This is harmless if the object tree was sealed without bytecode.

7. **Freezer check-then-copy (`prepare_pair_inputs.py:61-66`).** Forcing and regional-plane hashes are checked on the source before copying, and the copies in `files` are not re-compared afterwards.

8. **Freezer provenance gaps (`prepare_pair_inputs.py:81-90`).** The acceptance record's own SHA is not written into provenance or `pair_inputs_02.json`. The direction values are bound only through the acceptance-pinned case manifest, not compared with the approved numbers in code. The key lookups at 86-90 happen after `mkdir`, so a missing key leaves a partial directory, which you have accepted.
