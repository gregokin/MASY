## Verdict

No High findings. One Medium, in `audit_cuda_genesis.py`: the manifest states several facts as literals that the audit never checks on the state it loaded. With that fixed, the preservation and acceptance approach is sound and I see no source reason to withhold the genesis or the TIFF.

This is a source-only read; I ran nothing and saw no arrays or logs. The failed run's original worker source is not in the packet: `candidate/relax_cuda_worker.py` is already the corrected (device read-back) version, which has not run at full scale in that form.

## What the source confirms

- **No commit or transport in the audit.** It calls only `is_already_committed`, `avalanche_to_stability` and `validate_avalanche_result`, and requires `iterations==0` with the same holder objects returned (`audit_cuda_genesis.py:58-65`).
- **No tolerance on the committed predicate.** The native predicate recomputes `voxel_column.mass_kg.sum(axis=-2)` on whichever backend holds the arrays and compares bitwise (`reference/maple/surface/topographic_commit/commit.py:1037-1040`). A CPU/CUDA reduction-order difference is therefore a real backend property; validating on CUDA is the unchanged native predicate, not a waiver.
- **The inventory bound is not a waiver.** The only bound in the audit is the native `summation_error_bound_kg` on whole-bed class totals (`:77-78`), the same one the accepted helper uses, and stricter here because the avalanche net is not subtracted.
- **Baselines are not rewritten.** The audit writes only `manifest.json` and `result.json`; both device round trips are compared against the full eight-holder digest (`:66`, `:73`).
- **CPU-only export is legitimate.** `export_relaxed.py` never evaluates the order-dependent predicate. It relies on artifact byte hashes and on `reference + offset`, an elementwise add that is order-independent; the audit checks that elevation bitwise on both backends (`:87-88`).
- **Admission order is correct.** `admit(host, device, what)` in `reference/gpu_contract.py:68` matches both call sites (`audit_cuda_genesis.py:56`, `relaxation_cuda.py:41`).
- **Profiles and gates remain.** The audit and worker use the terrain CUDA profile, the export uses the terrain CPU profile with commit and package digest matched to the manifest (`export_relaxed.py:28-31`), and the UUID gate runs before any array work.

## Medium: manifest literals not derived from the audited state

`audit_cuda_genesis.py:92-113` writes these as constants:

- **`commit_count=1`**: never asserted on the loaded holder. Only `last_commit_time_s==0.` is checked, implicitly, by the predicate.
- **`reference_surface='original compiled surface; …'`**: the loaded `reference_elevation_m` is never compared with the compiled case's.
- **`cpu_native_already_committed=False`**: hardcoded. Only the voxel-sum difference is computed, and a count of zero would not contradict the literal.

Minimal fix, with no new physics or tolerance, placed after line 58:

```python
ct=h['committed_topography'];c0=c.committed_topography
assert ct.commit_count==1 and float(ct.last_commit_time_s).hex()==(0.0).hex()
assert np.array_equal(ct.reference_elevation_m.view(np.uint64),c0.reference_elevation_m.view(np.uint64))
assert h['fixed_base'].sha256==c.fixed_base.sha256 and h['domain'].sha256==c.domain.sha256
cpu_ok=is_already_committed(h['sediment_ledger'],ct,h['voxel_column'],h['active_layer'],g,eps,0.)
```

Then record `cpu_native_already_committed=cpu_ok` and assert `not cpu_ok` if that is the claim. This needs a short re-run of the audit and a new manifest hash, not a solver rerun.

## Low, for honesty only

- **`source_unchanged=True` and the "callback returned / device recheck passed" evidence** are inferred from the original process, not re-verified. The only gate is that `progress.json` has `elapsed_s` (`:109`). Assert `phase=='native_avalanche_converged'` and `exit_code==1` near the top, and word the field as asserted in the solve process.
- **Genesis file hashes are first recorded by the audit.** The original run died before writing a manifest, so nothing binds the files to it beyond their directory and the recorded stderr and launch hashes.
- **`manifest.json` is written non-exclusively** (`:114`). A second audit attempt would silently replace it and list its own stale hash in `artifacts`; the export then fails closed. Use `open(...,'x')`.
- **The manifest pins the GPU UUID but not the CuPy/CUDA build**, which is what the bitwise predicate actually depends on. Record `cp.__version__` and the runtime version. Coupled runs should assert the native predicate at load rather than route to a commit: I did not trace whether a false predicate there would raise or recommit and rewrite the baselines.
- **Host admission in the audit undercounts by about one payload** (the loaded compiled case); immaterial at 1.24 GB RSS against the 3 GB cap.
- **The export's digest equality at `export_relaxed.py:18` is vacuous** for the audit manifest, since both fields come from one variable. It is harmless because the manifest hash is passed in and every artifact is hashed.
- **The worker's nonconvergence evidence path** (`relax_cuda_worker.py:72-87`) has never executed. The scalars it serializes look host-typed through `to_float`, but I did not confirm `boundary_wrap_activity_kg` on the footprint route. Wrapping them in `float()`/`bool()`/`int()` would guarantee the JSON is written before the rethrow.
