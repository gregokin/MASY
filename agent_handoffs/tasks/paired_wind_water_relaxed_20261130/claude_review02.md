**No High findings. Two Medium remain, both cheap to close without touching the active solve.** Everything here is from reading only; nothing was run.

`accepted_source/avalanche_initialization.py` is not in this packet (nor in the reference tree), so I could not inspect the export helper. `export_relaxed_elevation_geotiff`, `relax_compiled_case` and `_digest` are judged only through their call sites.

## Medium

**1. `candidate/export_relaxed.py:44` — the published raster's orientation is never checked by the script itself.**
- `z` and `mask` are south-first: the worker saves `world_elevation_m` as `elevation_south_first.npy` (`relax_full_worker.py:78`), and the export flips both itself at lines 38 and 50.
- They are passed with `row_order='north_to_south'`. In native, `row_order` declares the order of the array supplied (`reference/maple/case_tools/importers/readers.py:211-242`).
- If the helper uses the native meaning, the result is either a refusal on the mask check or a mirrored raster. If it means the target raster's order, the call is correct. I cannot tell which from the packet.
- Nothing after line 44 reads the target back, and the exclusive writer means a wrong file needs manual removal.
- Minimum fix: after line 44, read the target and assert `written[valid] == np.flipud(z)[valid]` bitwise, with nodata elsewhere. If the DEM dtype is narrower than float64, record the maximum quantization difference in the receipt instead.
- If Root's 7x7 GeoTIFF smoke used a north/south-asymmetric fixture with south-first input and this same argument, that settles the semantics; the readback is still worth its three lines.

**2. `candidate/relax_full_worker.py:94-101` — manifest assembly is still unexecuted (residual of prior M2).**
- `check_genesis_persistence.py:21` cuts the block at `record=dict(relaxed.record)`, so the full-record `json.dumps` at line 101 was not part of the 7x7 evidence.
- The prior review noted `check_relaxation.py` dumps only `record['convergence']`.
- If any value in `relaxed.record` is not JSON-serializable, the active run fails after the solve with verified artifacts but no manifest, and the convergence record is lost with the process.
- Minimum fix, no re-solve: on the existing 7x7 namespace, run `json.dumps(dict(ns['relaxed'].record))`. That tells you now whether the active run will get past line 101.

## Worker's direct `compile_case_package` call

No finding.
- **Fresh object:** it returns the in-memory compile via `dataclasses.replace`, with no cold reload (`reference/maple/experiment/orchestrator.py:428, 482-488`).
- **Writes:** it publishes only into the copied `R/case`, and its temp directory follows the controller's `TMPDIR`.
- **`execution` override:** replacing the block drops only `device_id` and `deterministic_scatter` (`core/parameters/execution.py:84-96`), and `execution` is excluded from case identity (`case_tools/provenance.py:454`).

## New controller `run_relaxation_safe.py`

No High or Medium for future use.
- Handlers only set a flag and are installed before `Popen`.
- Spawn, `/proc` read, `launch.json`, loop and cleanup are all inside the `try`/`finally`.
- The `/proc` stat index 19 is the start time.
- Group TERM, then KILL, then reap is correct, because the unreaped leader keeps the group alive.
- Negative exit codes are mapped to a reason.

One Low: a signal landing after the child has already exited 0 gives `exit_code=0` with `termination_reason=controller_SIG*` and controller exit 2. That is conservative but ambiguous.

## Prior findings

| Prior | Disposition |
|---|---|
| M1 bitwise DEM assert | Closed by Root's actual full-grid pass. |
| M2 persistence block | Closed for lines 65-93; lines 94-101 remain (Medium 2 above). The check executes `full_relaxation_02_LOCAL_ONLY/used_relax_full_worker.py`, so confirm that block matches the worker actually used. |
| M3 controller orphaning | Closed in source for the new controller. |
| L4 pre-solve semantics gate | Open, Low. Still no assert of closed edges or 34°/1e-6/10000 in the worker; it rests on the pinned config. The zero-iteration wrap figure still must not be cited as no-wrap evidence. |
| L5 literal manifest fields | Partly closed. The export re-hashes the DEM before and after against the manifest (`export_relaxed.py:35,45`). The `initial_case` tree is not rechecked in code and rests on Root's stated pre-publish recheck. |
| L6 RSS label and exit reasons | Closed (`run_relaxation_safe.py:33,66`). |
| L7 post-commit genesis | Open, Low. Only the snapshot `reason` string says it; the manifest does not. |
| L8 `initial_mobile_state` | Open, Low. No assert; it rests on the pinned no-seed config. |

## New Low items in the export

- **Raster not tied to the digested state:** `z` comes from a separate `.npy` outside the 8-holder digest. One assert of `committed_elevation_m` from `committed_topography.npz` against `z` on the mask would tie it.
- **Stranded target on late failure:** a failure at lines 45-52 leaves the GeoTIFF without a receipt, and the exclusive writer then refuses a rerun. Computing the deltas before line 44 avoids that.
- **Artifact coverage:** `record['artifacts']` is not asserted to include `native_state.npz` and `elevation_south_first.npy`.
