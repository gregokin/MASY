# Paired bare-terrain CUDA runner (`masy.paired_terrain_runner`)

The separately named [2026-12-03 current-source candidate](current_upstream_integration_20261203.md)
adds versioned native hydraulic parameters. This historical profile retains its
original source pins, input schema and explicit limiter setting.

Status: experimental separate CUDA profile. Claude authored the coordinator; Codex
reconciled the native APIs and independently checks its actual execution. The native
footprint interface and source/diagnostic checks pass; full Moab sequence and
performance acceptance are recorded separately in the task receipts. Combined
persisted restart and scientific validation remain outside this profile.

## What it does

One process runs one scenario kind from the shared saved avalanche-relaxed native CUDA
bed:

| kind | event 1 | event 2 | event 3 | event 4 |
|---|---|---|---|---|
| `wind` | wind (`wind.yaml`) | water | wind (`wind.yaml`) | water |
| `null` | null wind (`null.yaml`) | water | null wind (`null.yaml`) | water |

Every wind period is one continuous native record followed by the genuine native
finalizer and the native SYRUP wind handoff. Every water event is one native storm
occurrence plus as many zero-rain native recession occurrences as the lifecycle asks
for. The module orders native calls, admits memory, checks identities and writes
scalar receipts. It contains no transport, soil, hydraulic or commit formula, no
calendar, no vegetation model, no ET and no daily hydrology, and it never imports LEAF
or a daily session.

## Entry points

- `main(argv, *, runtime)` matches how `triplet_runtime._worker_main` calls an entry
  point (`target(argv, runtime=runtime)`). Roster name: `masy.paired_terrain_runner:main`.
- `run(runtime, argv)` is the requested signature and only forwards to `main`.

`runtime` must be exactly `triplet_terrain_runtime.TerrainCudaRuntimeContext`; the
runner uses `record()`, `recheck()` and `source_profile`. The LEAF provenance in the
runtime record is copied into the result and otherwise unused.

Arguments: `--inputs PATH --inputs-sha256 SHA --output NEWDIR --run-dir EXISTING`, plus
optional flags: `--failure-diagnostics` (opt-in holder dump on failure) and
`--no-boundary-diagnostics` (skip the per-boundary inspection dumps).

`--detailed-water-diagnostics` adds an exclusively created local
`water_diagnostics_LOCAL_ONLY.jsonl` journal (4 GiB aggregate cap, rotated into
128 MiB parts without dropping any record). An observational
instance adapter calls the original native `PondEvent.step` exactly once with
unchanged arguments and returns its result or re-raises its exception unchanged.
It records every escaping step exception with its full traceback, native clock,
attempted timestep and rainfall, including attempts beyond the native evolve
result's first-100-message limit. It restores the original method slot after
each evolve call. Every evolve result records the native rejection counts and
retained messages, stop reason, native timings and the last accepted record's
scalar/array metadata. No device arrays are downloaded during stepping.
Accepted water audits are written immediately, before later events can fail.

On failure the runner also saves the last accepted native water state and
floating payload arrays, structure, timestep-cap metadata and best-effort native
audit in `active_water_last_accepted_LOCAL_ONLY.{npz,json}`. These are bounded
local inspection files, **not restart checkpoints**. Failure to write detailed
evidence stops further stepping and is reported; it never permits an incomplete
water event to finish. Original physics, tolerances, state and inputs are unchanged.
Full stdout/stderr must also be retained by the launcher. All these diagnostics
may contain simulation payloads and remain local under source-only review.

The optional diagnostic `--replay-reference PATH --replay-reference-sha256 SHA`
gate requires the original accepted `wind_1`, `water_1`, `wind_2` snapshot hashes
and exact native clocks. Before advancing beyond each replayed boundary it
checks every saved array bitwise against that original. A mismatch stops the
diagnostic replay before another event; inspection files are never loaded into
the native water authority. This gate requires detailed and boundary diagnostics.

## Inputs

`PATH/input_manifest.json`, schema `masy.paired_bare_inputs.v1`, bound by the external
SHA. Keys: `schema`, `files`, `genesis`, `scenario_kind`, `controls`, optional
`provenance` (not interpreted).

- `files`: relative path -> SHA256. Allowed names are `wind.yaml`, `null.yaml`,
  `jorn_defaults.json`, `jorn_soil_reference.json`, `scenario.csv`,
  `reference_regional_slope.npz` (all required) and
  `case/**`. Regular non-symlink files only; 64 MiB per file, 256 MiB total, 512 files.
- `genesis`: `{directory: <canonical absolute path>, manifest_sha256: <external SHA>}`.
- `scenario_kind`: `"wind"` or `"null"`.
- `controls`: exactly `{"friction_factor": <finite number > 0>}`. The paired case
  explicitly retains the previous Jornada hybrid value5.0.

All files are copied to `OUTPUT/inputs` (read-only, re-hashed) before any model work,
and the model reads only those copies. `case/**` is copied again to `OUTPUT/case`,
where the native package admission compiles it. The originals and the frozen copies
are re-validated after the genesis load and after every accepted event.

### `scenario.csv` (`masy.paired_bare_sequence.v1`)

```
# schema=masy.paired_bare_sequence.v1
# water_duration_s=600
# water_intensity_mm_h=360
# event_chunk_s=1
# max_event_calls=7200
# max_recession_occurrences=16
# water_movie_interval_s=10
# recession_movie_interval_s=60
event_id,event_type,event_file
wind_1,wind,wind.yaml
water_1,water,
wind_2,wind,wind.yaml
water_2,water,
```

ASCII, LF only, final newline. All eight controls are required exactly once; any other
key (including any date or calendar field) is refused. Numbers are plain decimals or
integers. The four rows are required exactly; for `scenario_kind: null` the wind rows
name `null.yaml`. The values are read from the file, not hard-coded. There is no
catch-up: every event starts at the actual native clock of the accepted head.

### Genesis

`manifest_v2.json` (schema `masy.native_cuda_relaxed_genesis.v1`) must match the
supplied SHA and list exactly `native_state.npz`, `committed_topography.npz`,
`sediment_ledger.npz`, `initial_available_fraction.npy`, `elevation_south_first.npy`
with SHA and byte counts (512 MiB each, 1 GiB total, streamed). It is hashed before
the load, after the load and once more at the end of the run. An `inspection_only`
snapshot is accepted as a genesis; nothing in the run is a combined restart.

Load and proofs, in order:

1. `load_state_snapshot` plus the exact `CommittedTopographyState` and
   `SedimentLedgerState` dataclasses. A snapshot with an airborne pool or a non-zero
   clock is refused.
2. Host checks against the frozen compiled case: `commit_count == 1`, commit clock
   exactly 0, voxel shape (`<= 140` voxels, one class), reference elevation bitwise
   equal to the compiled reference, fixed-base and domain fingerprints, initial
   fraction bitwise equal to the prepared context's, saved elevation bitwise equal to
   the committed elevation.
3. One `to_device_tree` placement of all eight holders and the fraction.
4. Native `is_already_committed(..., 0.0)` on CUDA must be true. No CPU predicate is
   evaluated and no baseline is rewritten.
5. Holder digest (below) equal on host and device.
6. The genuine prepared context is kept, with `fixed_base`, `domain` and
   `initial_available_fraction` replaced by the saved holders. The bed is built from
   the six saved holders. The prepared initial bed and preparation are then released;
   the sealed preparation is never modified.

Holder digest `masy.paired_bare.holder_digest.v1`: SHA-256 over the eight holders in the
order `voxel_column, active_layer, sediment_availability, committed_topography,
sediment_ledger, water, fixed_base, domain`, then the fraction. Dataclasses contribute
type and field names; arrays contribute path, dtype, shape and raw C-order bytes;
scalars contribute exact values (floats as hex). It is this runner's own reproducible
algorithm for comparing the two runs. The genesis author's digest
(`holders.relaxed_digest_sha256`) is copied into the result and is **not** recomputed,
because its algorithm source is not in this packet.

## Native owners and fixed values

- Case: `ncp.admit_package_case`, `native_dense_cuda_profile.prepare_native_dense_cuda_case`.
  Required: fixed base and domain footprint, `<= 100000` cells, one 200 um class,
  square cells, periodic x/y, closed surface edges, canonical bare vegetation
  (source `none`, no objects, zero cover/height/frontal area).
- Soil: `native_soil_config` is the parameter-only extraction of the existing
  `terrain_runner.build_session` logic: Jorn preset/reference hash check, owning
  Tietjen donor-depth law for the constant diffusivity, pure-sand texture,
  `supplied_final` FC/SAT/Ks overrides, three 0.1 m layers, open bottom, matrix history
  0/0. `initialize_native_floating_soil` runs on the loaded relaxed bed with initial
  relative saturation 0.25. A column shallower than 0.3 m refuses at start and before
  every water occurrence, as the existing runner does.
- Sediment: native PLOT1 last (sand) class constants. `splash=None`. Wet detachment
  is the native default.
- Event time: `max_dt_s=0.2, min_dt_s=1/1024, max_retries=12, max_steps=50000`.
- Completion: `hold_s=1.0, max_depth_change_m=1e-4, max_unit_discharge_m2_s=1e-3,
  deposit_mobile_at_flow_end=True`; every other default unchanged.
- Policy: `GpuPolicy` device 0, UUID from `runtime.record()`, 8 GiB host / 11 GiB
  device caps, 256 MiB host / 128 MiB device reserves, actual free-byte readers.

## Outlets

The initial topology uses the relaxed committed surface in a `(ny+2, nx+2)` array with
`-32767` on inactive cells and the outer ring. For each active cell and each D4 face
that leaves the footprint (grid edge or inactive neighbour, never wrapped): if the
opposite inward neighbour is active and strictly higher, the face is an outlet with
exterior elevation `2*z_edge - z_inward`. No minimum drop is added. A face whose
extrapolated value does not come out strictly below `z_edge` in binary64 is not an
outlet and is counted (`faces_rounded_to_no_drop`). Elevations of inactive cells are
never written. The table is frozen once and is identical for both runs; its SHA is in
`setup.json` and the result, and the rows are saved in `fixed_outlets_LOCAL_ONLY.npy`.

Before every native water occurrence, including pending recessions, the runner calls
`close_uphill_boundary_outlets(lineage, head, context, max_cells=100000, **quota)`.
A receipt that reports more outlets after than before is refused. Changed receipts go
to `outlet_closures_LOCAL_ONLY.jsonl`; the result carries counts and receipt hashes.

## Sequence

- `wh.start_wind_boundary(owner, bed, factory, bed_context=..., limits=..., terrain_source=...)`
  publishes the initial boundary with a zero-intensity schedule; no rain is advanced.
- Wind: any pending recession is completed first. Then
  `execute_finalized(head.bed, occurrence, head.t_s, vegetation=..., external_reserve_bytes=...)`,
  `wh.stage_wind_handoff`, release of the finalization and pool, `wh.adopt_wind_handoff`.
  `external_reserve_bytes` is the held native footprint minus the bed. A surface return
  from the handoff (`pending_recession`) is completed natively before anything else.
- Water: `lc.begin_occurrence` with a `PondEvent` on the carried topology and
  `constant_rainfall(start, start + duration, intensity)`; `evolve(target = t + chunk,
  stop_when_quiet=True, max_steps=50000)` until quiet; `settle_retaining_water`;
  `lc.close_occurrence` with the real completion capability. Pending recessions run as
  zero-rain occurrences, at most `max_recession_occurrences` per phase.
- Reaching `max_event_calls`, the recession cap, or a native stop that is neither quiet
  nor the target raises. A cap is never treated as completion.

Checks after each occurrence or wind: native audits close; per-class
`before - after - export` within the native closure bound; no water, history or bed
mass outside the footprint and no water-borne load left; the native lifetime ledger's
rain, drainage, outlet export and occurrence count equal the accepted audits exactly;
the adopted wind bed has exactly the candidate's class inventory. At the end the
whole-run class budget must close within the sum of the native bounds.

## Limits

| Limit | Value |
|---|---|
| cells / voxels / classes | 100000 / 140 / 1 |
| wind cohorts / blocks | 1500000 / 24 |
| wind accounting steps | exact sum of `ceil(duration/outer_timestep)+1` over the record (ceiling 4000000) |
| wind stage / work / receipt bytes | 256 MiB / 11 GiB / 1 MiB |
| handoff batch / scan / candidate / receipt | 64 cells / 11 GiB / 11 GiB / 1 MiB |
| native steps per evolve call | 50000 |
| surface history | 1024 frames, 2 GiB |
| boundary diagnostics | 4 GiB uncompressed payload in total |

## Output (all local)

- `progress.json`: rewritten atomically on every wind block and every evolve call.
- `setup.json`: identities, limits, digest, outlet metadata.
- `failure.json`: on any error; stage, active event, counters, head role (pending
  recession or active occurrence), error. Never complete, never a restart.
- `physical_result.json`: written as soon as native completion and accounting hold.
- `result.json`: adds movie receipt, compiled-runtime inventory hash, runtime origins
  hash and versions. `complete` is true only if the movie history closed complete and
  the final rechecks passed.
- `surface_history_LOCAL_ONLY/`: frames at initial, every wind block, wind end, water
  start, every 10 s of rain, every 60 s of recession, water end, each boundary, final.
  Elevation comes from `sb.current_routing_surface_m` on the live bed; water depth from
  the event state or the head.
- `boundary_<label>_LOCAL_ONLY.npz`: the six bed holders plus W, J, I, surface depth,
  face fluxes and routing source at the initial boundary and after each event.
  Inspection only. These dumps lack the full native restart metadata. The
  new accepted-boundary checkpoint is written separately; a failed inspection
  dump is recorded and does not replace that checkpoint.
- A movie error is fatal. An error in the opt-in failure dump is recorded next to the
  original error and does not replace it.

Only one JSON line per accepted event is printed. No array payload is printed or put
in a receipt; `_plain` refuses device arrays and arrays over 4096 elements.

## Qualification and limits

The native source pair is pinned in `sequential_terrain_cuda`; historical daily
profiles keep their separate source guards and defaults. The new native topology
keyword is `exterior_face_elevation_m`. Fixed exterior metadata follows native
refresh, event and handoff routes; native dry splash remains explicitly refused.

The compiled regional plane is compared with `reference_regional_slope.npz` in every
field before transport. It remains based on the original authored terrain. Neither
the relaxed terrain nor a later evolving surface becomes a new plane fit source.

Latitude is optional for this bare wind/water profile because it performs no PET.
The genuine admission still verifies any authored latitude; the existing PET API
continues to require one. A CUDA genesis may be read on another explicitly selected
device only if every saved holder is preserved and the native CUDA already-committed
predicate passes unchanged. No cache baseline is rewritten.

The lifetime water ledger is checked against native occurrence audits in their
original addition order. Engineering limits are finite refusals, including a1.5M
cohort cap,140 voxel levels, and the0.3m soil-depth requirement of the selected
equal-layer mapping. An error or limit never constitutes completion.

Source/code qualification and small synthetic execution do not imply full-domain
performance, long-storm completion or combined persisted restart acceptance. Exact
commands, source manifests, accepted scopes and later run results belong to
`agent_handoffs/tasks/paired_wind_water_runs_20261130/`. Actual arrays, terrain, forcing
and raw model logs remain local.

## Accepted-event restart

The accepted-boundary profile adds a durable native checkpoint at initialization
and after each fully accepted wind or water event, before the next event starts.
`last_checkpoint.json` names the latest MASY envelope and its external SHA256.
The envelope binds the exact native file seal, event cursor, input/source/runtime
identities, original routing reference, outlet closure history, exact clocks,
export ledgers and receipts. Native SYRUP serializes and restores all physical
state; MASY does not implement a second water or sediment model.

Within the qualified cold worker invocation, pass `--restart-from ENVELOPE.json`
and `--restart-sha256 SHA256`, the same immutable inputs, and a fresh output/run
directory. The same locked source pair, interpreter, physical GPU and device
class are required. The runner starts the next unexecuted event at the saved
native clock. Earlier wind, rain, export and growth are not replayed. Old
checkpoint files and referenced outputs remain retained. `--checkpoint-dir`
selects the new checkpoint destination; the default is `OUTPUT/restart`.

`--checkpoint-only` validates initialization or restore, writes its native
checkpoint and envelope, then exits before the event loop. Its report states
`physical_event_executed=false`. This supports fresh-process restore checks
without starting an expensive storm.

This profile is bare, dense CUDA only, with no active/pending water event, daily
bridge, preferential operator, vegetation or wind-mobile inventory. A failed
water event restarts from the preceding accepted event boundary, so its rain is
reapplied only within the new output lineage. An unfinished transport state is
never labeled complete. Source changes require a separately validated migration;
there is no automatic rebinding to a new upstream checkout.

The historical wind2 inspection dump requires the separately named
`--legacy-wind2-evidence FILE --legacy-wind2-evidence-sha256 SHA256` migration.
It checks all saved physical arrays bitwise, preserves layered water, matrix
wetting/intake, ponded water, face fluxes and the actual carried routing
generation, and authenticates the accepted prefix and fixed exterior/closure
evidence. It creates a new native context and accounting epoch at wind2. The
historical commit counter and prefix export audits were not saved; the migration
reports them as unknown, uses a fresh metadata counter with fresh caches, and
cannot claim complete historical export accounting. New checkpoints retain
these fields exactly. This limited importer is not a general NPZ restart reader.

Qualification status and exact accepted source hashes are recorded in
`agent_handoffs/tasks/accepted_boundary_restart_20261202/verification.md`;
a source candidate is not a completed computational qualification.


## Separate wind files for current-profile events (2026-12-05)

The current `masy.paired_current_runner` can opt in to
`masy.paired_bare_sequence.v2` with `masy.paired_bare_inputs.v2` and
`scenario_kind: wind`. All existing rain controls remain required. Replace the
sequence schema line and its two wind rows with:

```csv
# schema=masy.paired_bare_sequence.v2
# water_duration_s=600
# water_intensity_mm_h=360
# event_chunk_s=1
# max_event_calls=7200
# max_recession_occurrences=16
# water_movie_interval_s=10
# recession_movie_interval_s=60
event_id,event_type,event_file
wind_1,wind,wind_1.yaml
water_1,water,
wind_2,wind,wind_2.yaml
water_2,water,
```

The manifest must declare and hash both new root files, `wind_1.yaml` and
`wind_2.yaml`, alongside the existing required files. Each uses the native
`wind_forcing.blocks` YAML format. The runner reads each event's own native
occurrence and retains its file and occurrence hashes. Current v1 sequences
still reuse `wind.yaml` or `null.yaml`; their parsed records and setup metadata
are unchanged. Legacy input schemas, mixed rows, missing/unhashed files and
arbitrary paths do not admit the opt-in. A v2 null scenario is not defined.

Directions use the native **blowing-to**, clockwise-from-model-north convention.
If the rotated grid's +Y axis is called north and +X east, wind **from west**
has native direction 90 degrees; wind **from east** has native direction
270 degrees. No geographic rotation offset is applied to those model-relative
bearings. A shear velocity of 0.8 m/s means friction velocity, not wind speed.

The native accounting limit uses the larger of the two occurrence bounds,
using the existing exact per-block formula. Setup replaces the single
`wind_file` field with `wind_events`, recording each file/hash, occurrence
identity, duration and bound. The unchanged restart identity binds the complete
input manifest and parsed sequence; changing either forcing cannot silently
rebind a saved checkpoint or skip accepted events. No physics, hydraulic
parameters, completion criteria, native clocks or boundary policy are changed.

Qualification and actual run status are recorded separately in
`agent_handoffs/tasks/west_east_scenario_20261205/`. This interface description
does not establish scientific validation or active-event restart support.
