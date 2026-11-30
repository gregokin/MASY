# Claude source-only implementation reports

Boundary session 8a5ff84e-fae3-426f-9c58-758a5cf4b92d; exit0 reaped.

The opt-in footprint export-face interface is written across source, tests and doc; nothing was executed, so no test has been run and everything stays uncommitted.

## One thing you should know first
The existing lateral continuity updates **every** cell, so an active-to-inactive type-2 face would have poured the exported water into the excluded cell and failed the step's own balance. I therefore added an active-only selection in all three cores:

- **NumPy core:** the branch is taken only under the opt-in.
- **Numba `local_kernel` and CUDA `maple_syrup_li_cell`:** the selection is unconditional. Default results should be unchanged, because every face of an inactive cell is closed with flux exactly 0.0.
- **Provenance:** the kernel source text changed, so the reported `experimental_source_sha256` and Numba `module_sha256` differ from baseline.

The type-2 face law itself is untouched.

## Changed files and APIs
- **`pond_network.py`**
  - `PondTopology.exterior_face_elevation_m` is a new last field, default `None`: a tuple aligned to the sorted outlets.
  - `build_pond_topology(..., exterior_face_elevation_m=)` takes a mapping keyed by face or a sorted-aligned tuple.
  - It refuses active-to-active faces, non-positive or non-finite drops, the nodata value, and missing or extra faces.
  - The values are bound into the identity, geometry and topology digests, and `update_pond_topology` retains them.
  - A misaligned `dataclasses.replace` raises.
- **`experimental_hydrology.py`**
  - `build_local_inertial_geometry(..., open_face_exterior_elevation_m=)` and a new last field on `LocalInertialGeometry`.
  - The explicit drop feeds the existing `k_b` formula.
- **`experimental_numba.py`, `experimental_cuda.py`**: the continuity selection described above.
- **`pond_bed.py`**: `steepest_d4_descent(..., exterior_face_elevation_m=)` reads the face value, never the cell behind it.
- **`pond_transport.py`**
  - `_build(..., footprint)` and `face_network_from_geometry(..., footprint_outlets=)`.
  - `face_network_from_pond_topology` enables the rules when the topology carries the field.
  - The sign is outward from the donor, and the excluded cell owns no face.
- **`pond_hydraulics.py`**: `PondLedger.closure` evaluates face inflow on active cells under the opt-in.
- **`pond_event.py`**
  - `composite_mobile_balance(..., active=)` masks the divergence under the opt-in.
  - The refresh rebuild passes the values through.
  - Direct dry splash is refused at construction with footprint faces.
- **`floating_boundary_outlets.py`**
  - Each face is compared with its own fixed value, survivors keep their values, and nothing reopens.
  - New `max_cells=` keeps the 16384 default and admits up to `MAX_CELLS_CEILING = 131072`.
  - Byte preflights are unchanged.
- **`pond_checkpoint.py`, `floating_continued_checkpoint.py`, `layered_checkpoint.py`**: the rebuilds take the values from the reference topology, and the saved identity digests make any mismatch a refusal.
- **`tests/test_footprint_outlets.py`, `docs/footprint_outlets.md`**: new.

## Blockers and open items for Root
- **MAPLE export at a non-edge donor:** I did not inspect whether native MAPLE accepts an export request from a donor cell that is not on the bbox edge. The first coupled run will show it.
- **Closure receipt cap:** the 64 KiB cap is unchanged, which admits roughly a few thousand closed faces per boundary (my estimate). A larger simultaneous closure on the 95319-cell footprint is refused, not truncated.
- **Checkpoints:** files bind the exterior values by digest only, not as a stored array. Restart after an outlet closure remains unqualified, as before.
- **Config construction:** `layered_case` and the forcing/config side do not yet produce the opt-in.
- **Closure test fixtures:** the lifecycle closure test relies on the wind-handoff builders, whose helper modules (`fpond_builders`, `pond_helpers`) are not in this checkout. It skips if they cannot be imported, and I wrote it without seeing their signatures.
- **CUDA test:** it constructs `CudaSurfaceRouter` without `available_bytes_fn`. If that argument is required, the test will error visibly rather than skip.
- **Event-level coverage:** there is no full `PondEvent` step test with an excluded cell. Coverage is at the topology, router, transport, audit and closure levels.


Runner session 73ab3065-09f7-4426-8eda-dcbff39a63db; exit0 reaped.

I wrote the runner and its doc; nothing was run, imported or tested, and the code cannot complete a run yet because of the blockers below.

Files written (uncommitted, nothing else touched):
- `src/masy/paired_terrain_runner.py`
- `docs/paired_terrain_runner.md`

## Blockers for you to reconcile

1. **SYRUP digest is still zero.** `sequential_terrain_cuda.SYRUP_PACKAGE_SHA256` is all zeros, so `prepare_sequential_wind_cuda` refuses. I left it fail-closed. The runner only reaches it after genesis load, soil setup and the initial boundary.
2. **Two native APIs are not in the reference copy.**
   - `build_pond_topology(..., outlet_exterior_elevations_m=...)` does not exist there. The reference version also refuses outlets that face an inactive interior cell. I generate outlets on faces toward inactive interior cells as well as the grid edge, because the irregular footprint needs it; the new API must accept both.
   - `close_uphill_boundary_outlets(..., max_cells=100000)` does not exist there. The reference version has a 16384-cell module cap and compares against ring elevations, not fixed per-face values.
3. **Friction factor was not in the declared inputs.** `build_pond_topology` needs it, so I read it from a required `controls: {"friction_factor": ...}` key in the input manifest, with no default. The earlier runner's controls used 5.0.
4. **`masy.sequential_movies.SurfaceHistory` does not exist yet.** It is imported before any model work so its absence fails early.
5. **Entry point roster.** The worker calls `target(argv, runtime=runtime)`, which does not fit `run(runtime, argv)`. I provided `main(argv, *, runtime)` for the roster (`masy.paired_terrain_runner:main`) and `run(runtime, argv)` as a forwarder.

## Choices you may want to change

- **Holder digest is my own algorithm** (`masy.paired_bare.holder_digest.v1`), checked equal on host and device. The genesis author's digest is copied into the result but not recomputed, because its source is not in this packet.
- **Lifetime water ledger check is bitwise.** It assumes the audit inside the native close reproduces the one I take just before it; if GPU reductions are not repeatable this would fail a good run.
- **Outlet faces that round to no strict drop are skipped and counted**, since native refuses a non-positive drop. Zero outlets overall is refused.
- **Soil-depth guard of 0.3 m** is kept from the old runner, at start and before every water occurrence. Wind thinning a column would stop the run.
- **Boundary inspection dumps are non-fatal** if they fail (recorded in the result); a movie error is fatal. `--no-boundary-diagnostics` skips the dumps; `--failure-diagnostics` opts in to a holder dump on failure.
- **Handoff scan and candidate byte caps are 11 GiB**, because the native check includes the caller reserve.
- **Sequencing values are read from `scenario.csv`**, not hard-coded to 600/360/1/7200/16/10/60; the four rows and eight control keys are enforced exactly.
- **Not checked:** whether a zero-shear `null.yaml` passes the native wind resolver and finalizer.
- **Not compared:** the genesis `physical_uuid` is recorded but not matched against the runtime device.

The doc lists every API called, all limits, the output files and the same blockers.
