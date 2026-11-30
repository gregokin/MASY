**Verdict: no High findings. Two Medium findings, plus one preflight item I could not verify from this packet.** This is a source-only read of the five `candidate/` files against `reference/maple`; nothing was executed.

## Not reviewable from this packet
`masy.gpu_contract` (`GpuPolicy.gate/admit`, `footprint`, `device_leaves`) and `maple_syrup.native_case_profile` are not in cwd. Policy caps, UUID gating and source-profile verification are therefore unreviewed here.

## Medium

**M1 — Nonconvergence evidence is not captured on the GPU path** (`candidate/relax_cuda_worker.py:72`)
- The worker only catches `ai.AvalancheInitializationError`, which the GPU shim never raises.
- Native nonconvergence arrives as `AvalancheNonconvergenceError`, a `RuntimeError` (`reference/maple/surface/avalanche/callback.py:49,85`); shim refusals are plain `ValueError`.
- The failure is still hard: nonzero exit, `exit.json`, and a traceback carrying iterations, stalled flag and final angle.
- But `native_failure.json` is dead code, so the full scalar packet (gross moved, residuals, retained counts) is lost after a possibly hour-long solve. That conflicts with "preserve all failed evidence".
- Min fix: catch `BaseException`, write type, message and elapsed time, then re-raise. For `AvalancheNonconvergenceError`, also write `ai._solver_scalars(...)` of `exc.result` using the same host projection as `relaxation_cuda.py:88-95`.

**M2 — Export verifies a different source profile than the solve** (`candidate/export_relaxed.py:28-29`)
- Export uses `ncp.TERRAIN_PROFILE_NAME`; the worker used `TERRAIN_CUDA_PROFILE_NAME` (`relax_cuda_worker.py:42`).
- Export then ties only `maple_commit` to the manifest, not the package digest.
- Min fix: use the same profile constant (if the host profile is intentional, keep it) and add `assert source.package_digest==record['actual_source']['maple_package_sha256']`.

## Preflight cap — confirm argument order
`candidate/relaxation_cuda.py:41` calls `policy.admit(3*hbytes+32MiB, budget+hbytes+32MiB, …)`.
- On this path every native whole-volume copy is on the device: the snapshot (`commit.py:1542-1543`), the candidate (`1606-1607`), the stage copies (`1707-1708`) and the solver states.
- So `budget+hbytes` must be the device term and `3*hbytes` the host term.
- That is correct only if the signature is `admit(host, device, what)`. If it is `(device, host)`, the device preflight under-declares by roughly the full copy census; swap the arguments.
- Either way the controller's 3 GiB driver monitor (`run_relaxation_gpu.py:60-64`) remains the hard stop.

## Low, material to correctness claims
- **Stage log not asserted** (`relaxation_cuda.py:106`): it is recorded but not compared to `ai.EXPECTED_STAGE_LOG`, as the CPU helper does (`avalanche_initialization.py:492`). One-line parity assert.
- **Reference elevation not tied to source** (`relaxation_cuda.py:77`): the helper's identity check (`avalanche_initialization.py:522`) has no device analogue. Add a bitwise `array_equal` of the host `committed_topography.reference_elevation_m` against the source's. Native republishes the same reference (`commit.py:1780`), so it should pass.
- **Snapshot is non-restartable** (`relax_cuda_worker.py:86`): `inspection_only=True` forces `restartable=False` (`reference/maple/io/outputs/snapshot.py:915-917`). That matches the stated "not combined-model restart", but the later coupled launch cannot consume it through the native restart route unchanged.
- **Shim hashes not in the manifest**: the `relaxation_cuda.py` and worker hashes are bound only in `launch.json` (`run_relaxation_gpu.py:36-37`), not in `manifest.json`.
- **Gates are bare `assert`s**: the worker is safe (`-I -B`, no `-O`); run the export the same way.

## Confirmed by source
- **No copied physics**: the shim calls only the native callback factory, `force_commit_before_checkpoint`, `avalanche_to_stability` and native validators. The profile gate is 34° / 1e-6 / 10000, closed gravity edges, periodic air, with fixed base and domain required (`relaxation_cuda.py:26-30`).
- **Convergence**: the native callback raises unless converged (`callback.py:84-85`). The published state is re-solved natively and must be converged, not stalled, zero iterations, same objects (`relaxation_cuda.py:61-65`).
- **Holders**: the source digest is checked before and after (`:42,85`), commit count 0→1 at t=0 (`:31,66`), and the already-committed predicate is checked before and after (`:33,58`). The float64 class budget closes within the native bound (`:68-73`). Base and footprint are content-validated after download, and the footprint inventory check's free-form kwargs are valid (`domain_footprint.py:60`).
- **Transfers**: one `to_device_tree` (`:43`) and one `to_host_tree` (`:77`). Everything else is the fraction upload and scalar reads; there is no per-step mirroring in the shim.
- **Availability fraction**: the builder-free resolver call matches the native run path (`reference/maple/experiment/orchestrator.py:3305`).
- **Genesis**: committed topography and ledger are saved and reloaded, not rebuilt from the DEM. The eight-holder round-trip digest and the predicate are asserted (`relax_cuda_worker.py:89-106`). DEM mask and elevation are tied to the native compile, flipped (`:62-63`).
- **Controller**: signal flags are installed before the fork (`run_relaxation_gpu.py:33`). The whole child lifecycle sits inside `try/finally` with group TERM, then KILL, then reap (`:42-75`). Monitor failure or timeout stops only its own child.
- **Export**:
  - Required artifacts and hashes, the pinned DEM hash and the input hashes are checked (`export_relaxed.py:19-23,42-46`).
  - `z` is bitwise tied to the native committed surface on the mask (`:40`), and the mask to the original (`:49`).
  - `row_order='north_to_south'` goes through the native flip, which is its own inverse (`readers.py:227-242`).
  - There is an independent bitwise flipped readback (`:60-64`), an original re-hash, a source recheck, and cleanup only on a matching hash (`:65-68`).
