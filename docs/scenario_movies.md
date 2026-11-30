# Movies from the coupled daily runner

The terrain runner can record actual evolving landscape states across wind,
rain, recession, daily water use and LEAF growth. Enable `--record-movies` on
`tools/masy_triplet.py run-terrain` when starting a qualified, sealed run. This
adds diagnostics; it does not change forcing, solver timesteps, event completion
or plant update timing. A previous run with only final arrays cannot supply
storm history retrospectively.

The initial profile records the requested small Dense Moab–Jornada crop with three native
soil layers. It writes `movie_history_LOCAL_ONLY` inside the model output:

- Wind: actual states immediately before and after native wind execution.
- Full water events: actual states at event boundaries and the first normal
  native progress return at least two seconds after the previous rain snapshot,
  or ten seconds during recession. The final quiet state is also recorded.
- Daily updates: the accepted state after water use and plant publication.
  Weekly growth appears when LEAF's actual growth counter advances.
- Initial and final states: the same native physical bed, water inventories and
  canonical plant population used by the run.

No intermediate wind trajectory, subdaily plant update or interpolated physical
state is invented. Wind still uses the documented temporary dry-soil
approximation while SYRUP retains real water. Small-rain recharge is visible in
the accepted daily state; it does not become a separate full runoff event for
the movie.

Render after the model finishes, using the existing MAPLE CPU interpreter and
system ffmpeg:

```sh
/home/okin/MAPLE/.venv/bin/python -B tools/render_scenario_movies.py \
  /absolute/model/movie_history_LOCAL_ONLY /absolute/movie_output
```

The renderer produces:

| File | Recorded fields |
| --- | --- |
| `storm_water.mp4` | Surface water depth in mm, including recession |
| `storm_bed_change.mp4` | Net bed elevation change in mm since water-event start |
| `storm_soil_water.mp4` | Native stored water in mm in each soil layer |
| `combined_wind_water_growth.mp4` | Current elevation, surface water, net bed change since run start and biomass by plant location |
| `contact_sheet.png` | Actual keyframes from the same history |
| `render_receipt.json` | Input/source identities, frame selection, fixed display scales, file hashes and video/container facts |

Biomass is aboveground dry mass per cell area, binned using LEAF's own plant
locations and domain boundary mapping. It is not canopy cover. Soil water is a
stored depth per layer, not volumetric moisture. Bed change is net erosion or
deposition/redistribution, not an erosion rate.

The default storm selection is the first water occurrence with recorded rain
and an ending boundary. Use `--storm-event-id N` to choose another. Zero-rain
recession occurrences are distinct. `--water-scale log` is available for thin
surface flow; default scales are linear. Each movie uses fixed color limits.
The irregular active mask is grey; rows increase with model y and columns with
model x, with origin at the lower left. These are model coordinates in metres.

Video time is explicitly compressed by a variable amount. Each water snapshot
appears once; wind and daily boundary snapshots are held as identical repeated
video frames for about one second. Captions retain native elapsed seconds,
nominal date, phase, accepted day count and actual growth count. The scheduler's
nominal daily calendar and extra wind/rain/recession durations remain distinct.

The history format is `masy.movie_history.v1`: one compressed NPZ per frame,
an indexed exact native float timestamp (including its hexadecimal encoding),
and hashes binding every frame, static mask/reference and index. A completed
manifest is required for rendering. Capture is bounded to 512 frames, 4 MiB per
frame and 384 MiB of frame files; larger or longer histories refuse rather than
silently dropping data. Rendering streams frames and retains surface references;
it never loads a full time-by-voxel history. Diagnostics are not restart files.
Saved simulation payloads and rendered movies remain local under the existing
source-only Claude sharing policy.
