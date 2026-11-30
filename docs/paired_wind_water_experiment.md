# Paired full-footprint wind–water experiment

The requested comparison starts both experiments from one native avalanche-relaxed
landscape. It tests whether two wind periods increase the sediment subsequently
exported by two storms. It is a computational experiment with the Moab terrain and
the previously selected Jornada hydraulic parameters, without plants, evaporation,
transpiration, growth or interevent water updates.

The source raster is
`/home/okin/MAPLE/cases/moab_stream3_march2018/processed/resampled_025m_artifact_repair_v1/dem_025m_filled.tif`,
SHA-256 `f30957074267c5df1df2dc2b73ab2d95def3d77113f1a13d240bc8bbc6a992e0`.
The complete 357 × 267 grid has 65,982 active 0.25 m cells, covering 4,123.875 m².
The repaired raster replaces the older raster used by the example case; no crop,
interpolation or elevation offset is permitted. Sediment is one 200 µm sand class.
The existing example's horizontal nonerodible floor remains one metre below the
minimum active elevation, with the same native density, active-layer thickness,
voxel spacing, reduced-wind calibration and creep/avalanche parameters.

## Shared initial landscape

Compile one native MAPLE landscape and perform a native topographic commit with
the availability-aware avalanche callback and the actual fixed base and footprint.
The native repose angle is 34°, with its existing 10⁻⁶ degree stopping tolerance.
An iteration limit or stalled solve is failure. Rechecking the accepted landscape
with the native solver must converge in zero iterations. This is preprocessing at
the initial clock; it adds no wind or storm time to either experiment.

Keep the complete native voxel column, active layer, availability split, committed
topography, ledger, fixed base and domain. Save the native state plus the exact
committed topography and ledger separately, and prove that their read-back has the
same complete-state digest. Each experiment receives an independent copy of this
same accepted state. Neither experiment may reconstruct a bed from the GeoTIFF.
Initialize the same Jornada three 10 cm layers, initial relative saturation 0.25,
matrix history and open-bottom drainage for both experiments after relaxation.

Save a separate, reusable elevation GeoTIFF alongside the original, provisionally
named `dem_025m_filled_avalanche_relaxed.tif`. Preserve the EPSG:32612 grid, extent,
row orientation and NoData mask. Use float64 to retain native elevations; verify
the tags, mask and valid pixels after writing, and refuse to overwrite an existing
file. The original DEM remains unchanged.

## Ordered forcing

| Experiment | First period | First storm | Second period | Second storm |
| --- | --- | --- | --- | --- |
| Wind–water | 2 hours wind | 10 minutes rain + native recession | 2 hours wind | 10 minutes rain + native recession |
| Null–water | 2 hours null wind | 10 minutes rain + native recession | 2 hours null wind | 10 minutes rain + native recession |

Wind uses shear velocity **u\* = 0.8 m/s (80 cm/s)**, alternating 5-minute
blocks **toward SE and SW**, starting SE and repeating the same 24-block pattern
in the second period. MAPLE uses downwind bearings clockwise from north:
SE = 135°, SW = 225°. These are travel directions, not meteorological
directions from which wind originates.

Null periods use u\* = 0 with twelve 10-minute blocks. Native avalanching and
creep remain enabled. Null does not mean a frozen bed: avalanche movement remains
permitted; saltation-driven creep is expected to be absent without saltation.
Do not finalize airborne transport at individual wind-block boundaries. Genuine
native finalization occurs at the wind–water transition; retain and account for
any native completion time.

Every storm is 600 seconds at 360 mm/hour, or 60 mm. Each is followed by genuine
SYRUP completion/recession. Event durations add sequentially; the next period waits
for actual completion. No daily calendar gap, ET or subsurface catch-up is inserted.
Water and wind transport never overlap. Account for the entire storm and recession
when reporting sediment export. Limits are not event completion.

## Boundaries and temporary approximations

MAPLE uses periodic airborne sediment transport in both horizontal directions,
`geometry.surface_edge_policy: closed`, and
`regional_slope.runtime.physical_edge_policy: open_support`. The latter controls
airflow support, independently of sediment periodicity. Native creep and avalanche
links stay closed at physical footprint edges and skipped gaps. MAPLE's requested
boundary implementation is commit `79e22a8`; the existing integration branch adds
its previously reviewed passive-water handoff in the direct child `c4b9343`.

Wind treats the surface as dry even if native soil or surface water is present.
Carry the real SYRUP inventories unchanged; do not remove water to obtain this
approximation. Moisture suppression of wind transport remains missing, as recorded
in `wind_moisture_approximation.md`.

On 2026-11-30 the user selected **local downhill continuation at footprint
edges** to supply water-outlet exterior elevations. The full raster does not have
the observed exterior ring available for the earlier crop. Construct one fixed
exterior definition from the common relaxed initial landscape and use it in both
experiments. For a D4 face with an observed active cell immediately inward,
continue that local outward slope; a missing, flat or inward slope supplies no
invented positive minimum drop. Keep this explicitly labelled as estimated exterior
terrain, distinct from the observed DEM and actual bed inventories.

Retain the user's earlier approximation: at water-event boundaries, close declared
faces that have become uphill, and retain remaining downhill outlets. Log each
closure and the resulting outlet set so its effect can be considered when comparing
exports. Do not silently reopen faces, alter exterior elevations, or reset native
water or sediment. The native guard still applies to an unsupported outlet that
arises inside an active storm.

**SYRUP developer follow-up:** the current native pond topology only accepts
rectangular exterior-ring outlets and explicitly refuses outlets into inactive
interior cells. The full irregular footprint needs a narrow, opt-in, reviewed
face-based outlet interface carrying fixed exterior elevations at irregular
edges. Preserve the existing profiles, water law, closure accounting, routing
identities and checkpoint/source validation. Closing all footprint faces would
prevent the requested export comparison and is not a substitute for this work.

## Outputs and current readiness

Capture native diagnostic snapshots throughout wind, rain and recession for
movies of total elevation, change from the common relaxed initial bed, and water
depth. Use the same colour limits for corresponding movies in both experiments.
Record the actual global clock and event phase; a movie must not imply that
native transport was interpolated or that an unfinished event completed.
Stream bounded surface frames to disk; do not retain full voxel histories.

Report water-transported sediment export for each complete storm/recession and
the cumulative total per experiment, keeping wind export separate and preserving
any native separation between hydraulic and splash export. Include native class
budgets and outlet-closure histories before interpreting the hypothesis.

The full-grid native CPU cold admission and memory census passed. Its initial
3,050,208-slot wind buffer has a conservative wind workspace estimate of
14,952,160,314 bytes and does not fit one available 11 GB GPU. A smaller
1,500,000-slot engineering capacity yields 9,844,224,954 bytes before foreign
resident resources. This is a candidate requiring actual device preflight and
capacity checks, not a validated run or a change to the wind law. The native
capacity guard must remain active.

The small native irregular fixed-base relaxation, hard nonconvergence refusal,
source preservation and exact GeoTIFF orientation/mask/tag checks passed.
The full relaxation and publication have separate receipts under
`agent_handoffs/tasks/paired_wind_water_relaxed_20261130/`.

The complete relaxed landscape is now saved as
`dem_025m_filled_avalanche_relaxed.tif` beside the source raster. Its SHA-256 is
`866b51d8bb5a9ac8d0c530f797645306018a35565063fba094985e12eac4c6c9`.
The 80.206-second native solve ran on physical GPU0
`GPU-5c8bd3d4-2885-82c6-a0f0-ad2b7f87b871`, reaching a maximum slope of
34.00000099989074° within the unchanged native tolerance. There are no
base-governed or unresolved-supply exceptions. The elevation change ranges from
−2.050294884380037 m to +0.5770759290949172 m. The original raster's hash is
unchanged. The earlier unfinished CPU solve was deliberately stopped after
888 seconds when the GPU fixture had proved identical to the CPU fixture.

The complete bed is retained under the task's
`gpu_relaxation_full_01_LOCAL_ONLY/genesis/manifest_v2.json`, manifest SHA-256
`330ac5c3df7b04bbed12628013930a799650b11d8198e1eb2ad72e936d3aa82e`.
Two independent cold GPU copies pass MAPLE's unchanged already-committed
predicate, have identical complete-state hashes and need zero further avalanche
iterations. The global class inventory is identical before and after relaxation.
The original case and its frozen regional-slope context are retained separately;
future paired runs must bind that context and use the complete bed, preserving
the original reference elevation and its relaxed offset.

This complete-bed archive is qualified for **CUDA initialization**, with native
clock zero and commit count one. CuPy is 14.2.0, CUDA runtime 12090 and driver
API 13000. CPU recomputation changes 49 cached column sums by at most
1.1368683772161603×10⁻¹³ kg, so the CPU bitwise committed predicate refuses it.
The saved GPU baselines were preserved without rewriting them or weakening a
guard. The original worker's post-save CPU check failed; the subsequent cold
CUDA audits passed, and all original evidence is retained. This is not a
qualified CPU continuation or combined-model restart. The GeoTIFF is the
separate elevation input for future newly initialized domains.

The same directory also contains
`dem_025m_filled_avalanche_relaxation_delta.tif` and
`avalanche_relaxation_comparison.png`. The delta is relaxed minus original
elevation in metres: negative is erosion and positive is deposition. The
float64 GeoTIFF retains every value, the original georeferencing and NoData.
The PNG shows before/after elevations on one scale, the full difference range,
and an explicitly labelled ±5 cm colour view. Final surface cut and fill are
both approximately 10.586 m³; these are final differences, not gross transport.

**Neither coupled experiment has been launched.** The user explicitly instructed
MASY to wait for the SYRUP developer's commit before coupled runs. Requalify that
committed source with the required integration interfaces before running; no
uncommitted SYRUP physics or historical pairing is silently substituted.
