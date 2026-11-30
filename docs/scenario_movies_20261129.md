# Moab–Jornada scenario movies — 2026-11-29

The requested 240-second storm movies and a combined wind–water–growth movie
were generated from a new, completed eight-day run. The recorder saved 233
actual native states, totaling 58,746,561 bytes of compressed surface/layer
frames. It did not change forcing, solver targets, numerical controls, completion
rules or plant update timing.

Local viewing page: `outputs/scenario_movies_20261129/index.html`.
Media and simulation payloads remain local and are excluded from Git and Claude
source-only review packets.

| Movie | Recorded states | Video frames at 12 fps | Duration |
| --- | ---: | ---: | ---: |
| `storm_water.mp4` | 219 | 219 | 18.25 s |
| `storm_bed_change.mp4` | 219 | 219 | 18.25 s |
| `storm_soil_water.mp4` | 219 | 219 | 18.25 s |
| `combined_wind_water_growth.mp4` | 233 | 373 | 31.083333 s |

The combined movie contains both wind boundaries, the rain and recession,
accepted daily water-use/plant states, and the actual weekly growth update.
Boundary states are held as identical repeated video frames. Captions show
nominal dates, native physical elapsed seconds, process phase, accepted day count,
biomass and growth counter. Video time uses variable compression; no spatial or
temporal interpolation is applied. Wind is represented by its true before/after
states, without invented intermediate transport frames.

Surface water and stored soil water use mm; the three soil panels show stored
water depth in each layer, not volumetric moisture. Storm bed change is relative
to the water-start frame. Combined bed change is relative to the run's initial
surface. Biomass is dry aboveground mass per cell area at native plant locations,
not canopy cover. Fixed color scales, an irregular-mask background and model
x/y coordinates are used throughout. See [the capture and rendering interface](scenario_movies.md).

## Physical execution and checks

The exact previously accepted input manifest was reused:
`225a0ba22876b78ec5375b3a4ca35d7be54e15a9794b6611088b53bf63488cc8`.
The case is the 128×128, 0.25 m MAPLE Moab Stream 3 crop with 13,125 active cells,
Jornada three-layer soil and the native synthetic grass/shrub population of
10,146 plants. Root remapping and the test outlet approximation are unchanged.

The run accepted eight nominal days, two 0.5 s winds, the 5 mm reduced-rain day,
the 24 mm storm at 360 mm/h, eight plant withdrawals and one weekly growth
update. Rain lasted 240 s; genuine native recession lasted 960.55 s. Native
water-event end time and 24,386 accepted water steps match the previous run
exactly. Final physical elapsed time is 692401.5499999998 s, retaining the
documented additional event time outside the nominal daily calendar.

Physical execution used GPU 0, UUID
`GPU-5c8bd3d4-2885-82c6-a0f0-ad2b7f87b871`, and finished in 7138.09 s wall time
(118.97 min). The owned model exited 0, was reaped, and released the GPU.
Peak RSS was 1,090,551,808 bytes and peak selected-device driver allocation was
967,835,648 bytes. Existing finite CPU/wall/memory guards were unchanged.
Rendering ran separately on CPU with system ffmpeg.

Independent native accounting passed: aggregate water residual
`8.17e-14 m³` against its owning `5.67e-4 m³` bound, and maximum class residual
`1.68e-10 kg` against the owning `0.04052 kg` bound. Evaporation was 1.499800 m³,
transpiration 6.189437 m³, and biomass changed from 158.646630 to 158.849738 kg.
These establish computational execution and accounting, not scientific calibration.

The recording run was compared with the previous qualified run, spanning the
documented MASY observer addition while retaining its native source packages.
The strict comparison found exact final surface water (both final arrays dry), active/voxel
sediment, routing-source and individual biomass arrays; water-ledger scalars,
plant counters and physical clock records also match exactly. W/J/I contain
small low-bit differences: at most 6 ULPs in stored water and 2 ULPs in each
front/intake history. The largest depth difference is `5.204e-18 m`.

The retained strict attempt failed on those differences. The follow-up comparison
uses the actual owning native eight-operation FP64 coefficient (`32ε`) as a
per-element relative agreement criterion for W/J/I only, with no absolute floor.
This is a borrowed numerical agreement criterion, not a prediction of multistep
error. Its adoption after the strict failure and the unidentified cause are
recorded explicitly. No model settings, saved values or physical conservation
tolerances were changed. Bitwise reproducibility is not claimed for W/J/I.

Every frame's file integrity, mask, shape, native clock, day/growth labels and
biomass total was checked. Final movie water/soil and total biomass were bound
to native diagnostic output. Elevation is read live through the owning
`current_routing_surface_m` API, including pending bed changes; the older native
diagnostic NPZ has no independent final elevation field. Its source was reviewed
and the native CPU capture comparison passed.

All four actual H.264/yuv420p movies passed mandatory ffprobe decode/frame-count,
rate, duration, dimension and file-hash checks, chained to the audited history
and reviewed renderer. The actual contact sheet and decoded storm water, soil,
bed and combined growth previews were visually inspected.

## Sources and retained evidence

The run used MASY `01ffe95e923654a6af20b719f0d80bd237de982f`, package
`dcb82e6043ec5a71109ae25560a451d4f92bb522ee4a9ba97599f77865e9c5df`,
with the same accepted MAPLE, SYRUP and LEAF packages as the previous qualified
run. Source lock:
`e214ef8226ca000abf73a461a2b5e0e74e54baaa2c863a6bff29de9b060ad076`.
Actual result SHA-256:
`f8f14496d9927c18520516c4cf9eead581aa1f64372e1751811ec787b2e91219`.

Task evidence is under `agent_handoffs/tasks/scenario_movies_20261129/`:
bounded Claude source-only author/review sessions, exact submitted-file hashes,
Root dispositions, native CPU comparison, synthetic encoding/corruption controls,
qualified runtime receipt, owned run/exit records and native/history/media audits.
The tool frontend returned 143 on later session polling, while the owned
supervisor's stdout and exit record report model exit 0/reaped; the full model
result, audits, host PID disappearance and released GPU independently establish
physical completion. No frontend success is inferred from that discrepancy.

The temporary [dry-wind moisture approximation](wind_moisture_approximation.md),
user-approved uphill-outlet closure approximation and SYRUP follow-up remain as
documented in the [prior computational qualification](terrain_triplet_readiness_20261128.md).
Movies are bounded diagnostics, not a combined restart or a new large/windowed
GPU qualification.
