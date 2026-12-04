# Current upstream integration — 2026-12-03

This integration is accepted for bounded Dense, bare-terrain CUDA coupling.
The [qualification record](current_upstream_integration_20261203_qualification.json)
binds the actual source commits, independent reviews, immutable runtime and
completed public cold-worker checks. Detailed local evidence is retained under
`agent_handoffs/tasks/upstream_integration_20261203/`. No old run is migrated.

The new profile composes MAPLE main `4e08ad1` and SYRUP main `d12ee637` with
the previously accepted integration extensions. Those extensions supply passive
water carry, irregular-footprint outlets, native wind handoff and accepted-event
restart; neither upstream main alone contains the complete previous MASY interface.
The isolated MAPLE composition is `cac231e92ce963ee749a413be50ae8fd5d0c1e2c`,
package `a73ff6e6946d8ff4d7c0b0998c02ae6ce3d9a94da5c0086cdb1afdc9d79f61bc`
(425 files). The composed SYRUP package is
`555ba7405e7e237bd90ef68425001701f059f10489eeaea643eccdd71a0799f8`.
Final commit identities, review receipts and source manifests must accompany
publication; a package hash alone is not the run's full provenance.

The accepted implementation commits are MAPLE `cac231e`, SYRUP `14e3c3e` and
MASY `52f15a4`, each on `integration/masy-current-upstreams-20261203` in its owning
repository. The MASY primary branch also records this qualification; its receipt
commit does not alter the tested implementation branch or runtime source ref.

The authored 128-cell public GPU checks completed wind–water–wind–water and
null–water–null–water. A fresh process resumed after the first water event,
executed only the remaining wind and water, and matched all 49 saved arrays,
bed/routing/configuration, native clocks, scalar accounting and transport
counters exactly. Only the diagnostic movie-frame counter is excluded. Wind
and null began with identical physical holders. Native water/class audits
closed, surface water was carried bitwise by wind, and no water reset occurred.
Actual loaded compiled libraries and run-owned CUDA cache were inventoried.
These are small synthetic compatibility/restart checks, with the limits below.

## Separate profiles and parameters

The historical paired runner keeps its v1 input schema and source pins. Its
local-inertial `off` choice is now explicit, preserving its numerical meaning
under a changed upstream default. The current profiles are:

| Component | Name |
|---|---|
| Native case/source | `native_maple_terrain_20261203_case_latitude_cuda_v1` |
| MASY runtime | `masy.paired_bare.current_20261203.cuda.v1` |
| Wind adapter | `masy.sequential_bare_terrain.current_20261203.cuda.v1` |
| Coordinator | `masy.paired_terrain_runner.current_20261203.cuda.v1` |
| Inputs | `masy.paired_bare_inputs.v2` |

V2 retains the v1 files, genesis and ordered four-event sequence. Its controls
contain the explicit friction factor and a native hydraulic parameter object:

```json
{
  "friction_factor": 5.0,
  "hydraulics": {
    "kind": "local_inertial",
    "limiter": "donor",
    "friction_treatment": "implicit_quadratic",
    "momentum_weight": 1.0,
    "cfl_max": 0.5
  }
}
```

The `kind` is required. Other fields use SYRUP's strict native parameter parser,
including its user-selected donor default for local inertia. Explicit `off`
retains the historical operator; damping is explicit. `implicit_pressure` uses
its own typed native control and positivity treatment. Unknown keys, boolean
limiters and combinations that the selected native method refuses are errors.
The parameter object is part of the hashed input manifest. Setup records the
effective values, and the checkpoint identity includes every canonical typed
physical control. A restart cannot silently change method, limiter or weight.
The current runner takes these parameters from the manifest; a CLI limiter
override is refused.

This composed native source retains the Dense-only donor gate for every
`PondEventControl`, including an event without floating soil. A windowed event
requires explicit `off`; a windowed donor event is refused before initialization.
This gate is stricter than the newly published SYRUP main and is retained until
windowed donor coupling has its own qualification.

Method 5 remains available through SYRUP's verified-Plot-1 parameter-file
workflow. The paired irregular-footprint profile refuses it before device/case
work: its native D4 graph reads the source raster/ring and does not consume this
profile's frozen per-face exterior elevations. No alternative exterior law,
filled terrain or hydraulic implementation is supplied by MASY.

Implicit pressure is an experimental opt-in in this paired profile. Native
standalone CPU/GPU field comparisons pass, but the first coupled synthetic
test reached its unchanged nonlinear-convergence and minimum-timestep guards
before accepting a water step. That result is incomplete; it does not qualify
positive combined implicit-pressure completion. The accepted wind boundary is
retained, no next wind is started, and no tolerance or solver parameter was
changed to obtain completion. Completed paired checks use local inertia with
the explicit native donor default. Those earlier development checks bind MAPLE
composition `38fdf15` / package `76e0471b…`, SYRUP `f46c922c…` and the retained
pre-format MASY source. They are not retagged to the latest MAPLE composition.
The final source pair's cold-worker and restart results have separate receipts
in the task directory.

## Native state and run boundaries

All wind and water operations reuse the existing coordinator and upstream
engines. The new source association checks include both the fixed-base and
domain arrays in the CUDA transfer plan; the actual transfer counters must
equal that plan. A staged wind handoff records its actual source association,
and adoption requires the same association. Historical source descriptors
retain their exact original pins.

The [dry-wind approximation](wind_moisture_approximation.md) remains explicit:
wind ignores moisture suppression while SYRUP retains and accounts for real
soil and surface water. Wind and water never transport together. Native quiet
completion, conservative mobile-sediment settlement, unchanged solver clocks,
native routing triggers and complete bed ownership remain required. A resource
limit or rejected step is incomplete.

The current profile supports native accepted-event checkpointing on the same
qualified sources/backend/device. Old source-bound checkpoints and inspection
dumps cannot be rebound to this source pair. The current entry point refuses
legacy wind2-inspection migration. Active-water inspection remains diagnostic.
Neither the running water2 job nor any old runtime, checkpoint or controller is
updated by preparing this profile.

## Preparation and execution

Use an independently accepted four-source runtime qualification payload and
the genuine source bundle. The linked portable qualification record summarizes
the acceptance evidence; it is not the CLI's run-owned provisioning payload.
The accepted local payload is retained at
`agent_handoffs/tasks/upstream_integration_20261203/latest_public_runtime_01/qualification.json`.


```sh
/home/okin/MAPLE/.venv/bin/python -I -B tools/masy_triplet.py prepare --runtime current-terrain-cuda --qualification QUALIFICATION --qualification-sha256 SHA --destination NEW_CODE
/home/okin/MAPLE/.venv/bin/python -I -B tools/masy_triplet.py verify --runtime current-terrain-cuda --lock LOCK --lock-sha256 SHA
/home/okin/MAPLE/.venv/bin/python -I -B tools/masy_triplet.py run-current-paired --lock LOCK --lock-sha256 SHA --inputs INPUTS --inputs-sha256 INPUT_SHA --output NEW_OUTPUT --run-dir PRIVATE_RUN_DIR
```

The last command uses the lock's existing CuPy interpreter and selected physical
GPU. Restart adds `--restart-from ENVELOPE --restart-sha256 SHA`; initialization
or restore without transport adds `--checkpoint-only`. A lock verifies source
and import identity; its creation alone grants no transport or capacity claim.

## Lsat measurement and limits

MAPLE's new `maple.experiment.saturation_measurement` is a GPU-capable measurement
driver. Its supported flat coupled-saltation fetch differs from the reduced
terrain wind mode used here. MASY does not insert that diagnostic driver into
transport or infer a new saturation-length parameter. Published calibration
changes and the measurement driver are present in the composed MAPLE source;
the existing native terrain executor handles the evolving landscape. The latest
Lsat GPU adaptor commit also fixes singleton-axis topography initialization;
its ordinary two-dimensional metadata calculation is unchanged.

Qualification is bounded to the source-specific checks in the task receipts.
Tiny synthetic GPU results do not establish full-domain performance, Lsat
convergence, active-event restart, an old-checkpoint migration, windowed support,
live LEAF integration or scientific calibration. Saved model arrays and raw
simulation logs remain local; independent reviewers receive source only.
