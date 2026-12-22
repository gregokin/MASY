# MSL interaction design

User direction, 2026-12-05: MSL edits native model inputs through ordinary GUI
controls. Users can optionally inspect the corresponding YAML. They can inspect
results, adjust settings and regenerate where supported, and browse and reload
their previous work. This requirement applies across all five GUI phases and
model modes. It strengthens the existing Phase 1 foundation; the gaps below are
implementation work, not features already delivered by this design document.

## Current source integration — 2026-12-10

The current composition integrates the committed native u*ft initiation/continuation
policy, MSL controls and explicit wind-erosion water-loss policy. See
[current source, execution and qualification scope](current_masy_msl_20261210.md).
Arbitrary numeric u*ft entry remains unavailable in the committed MAPLE schema.
Older source qualifications and the dated punch-list records below remain historical.

## Next GUI session punch list — 2026-12-06

Status 2026-12-07: the isolated candidate now covers case/schedule Save,
worker library locations, component imports, µm diameters, native hard bed,
native soil-default display, native plant generation and the wind terminology.
Local API/native tests pass; browser verification is being completed. The
independent review of the larger implementation is blocked by Claude’s actual
quota (reported reset 16:50 America/Los_Angeles). No acceptance/publication or
live-GUI update is claimed; boxes remain unchecked pending that review.
Details: [candidate controls and model distinctions](gui_punchlist_controls.md).
No upstream physics, production job/lock or existing saved case is changed.
The required soil presets without native defaults and the plant edge-buffer
law remain open scientific choices.

- [ ] **Visible Save while editing.** *Candidate 2026-12-07 (cases only):* the
  case toolbar sticks to the top of the workspace and the inspector has its own
  save bar, both showing unsaved / unapplied-field / saving / saved-revision /
  failed / conflict status; both use the existing save path (focus flush,
  pending-edit refusal, Ctrl/⌘+S, revision conflict guard). Save publishes a
  revision only. The new sequential scheduler also has Save, saved versions and retained browser drafts. Original
  request: provide an obvious, readily reachable
  **Save** button while working on cases, schedules and other editable
  workspaces. Show unsaved changes, saving progress and confirmed saved status;
  preserve prior versions and do not launch a run as a side effect of saving.
  Cases already have a top-toolbar Save button (and Ctrl/Command+S), so check
  its discoverability and visibility while scrolling/changing panels and on
  laptop layouts. Extend the same explicit save interaction to schedules and
  other editors as those workspaces are implemented.
- [ ] **Choose the save directory.** Let the user choose the directory where
  cases/projects are saved through GUI controls, and show the resolved location
  clearly. Identify which machine owns the directory (local PC or remote
  worker). Explain the relationship between the library location, case name,
  saved revisions and any native case-folder/export destination; selecting a
  download location alone does not configure subsequent case saves. Preserve
  existing cases and their referenced assets when changing destinations.
- [ ] **Import existing case directories into the database (2026-12-07).**
  *Candidate 2026-12-07 (discoverability only):* the action is now
  **Import existing case folder…**; its dialog explains the new-case copy, the
  unchanged original, local upload versus allowed worker paths (configured
  roots listed), what is copied, the refusal reasons, and that historical
  layouts are not all compatible. Missing required documents are flagged before
  upload. No new format/migration support and no representative-case
  compatibility survey were done. Original request: provide a clear route from an existing folder such as `cases/xxx` to a named
  case in the MSL library, from either the local computer or the worker.
  Preserve the original folder, copy the authored inputs and required source
  assets, record their origin, and report missing files or unsupported formats
  before claiming a successful conversion. The existing whole-case Import
  already provides a basic directory-to-library route for supported native
  layouts; check discoverability and compatibility with representative existing
  cases, and identify any additional format/migration support needed. This is
  distinct from importing components into an open case or resuming a run.
- [ ] **Import selected portions of other cases.** Into the current case,
  import landscape, soils, plants, a complete schedule, or selected schedule
  events/blocks. Choose the source case/revision and components through controls,
  preview the changes, and preserve unselected parts of the target case. Include
  required source assets and record the donor case/revision and imported
  components as provenance. Check geometry, coordinate/unit, grain-class,
  soil-layer and species dependencies; expose shared-seed dependencies rather
  than silently changing unrelated generated components. Make replacement or
  schedule insertion/append explicit. Schedule-component import belongs with
  the Phase 2 scheduler and reusable schedule library.
- [ ] **Grain diameters in µm.** Show and accept particle grain diameters in
  micrometres, converting to/from native units while preserving physical sizes
  and saved-case interpretation. *Candidate 2026-12-07:* grain-class
  `diameter_m`, `diameter_min_m` and `diameter_max_m` cells show/accept µm via
  an exact decimal-point shift; the stored YAML/API value stays in metres. The
  native unit is read from `GrainClass` field dimensions and
  `maple.core.units.CANONICAL_UNITS`; the conversion is withheld if that unit
  differs from m. Unedited values are never rewritten. Other columns keep native
  units.
- [ ] **Hard bed beneath sediment.** Add controls to specify a hard/non-erodible
  bed under the sediment. Verify the owning native representation and any
  upstream work needed. Keep sediment erodibility distinct from the water
  profile's drainage/impermeability settings; do not silently equate them.
- [ ] **Visible Soil & water defaults.** Populate the controls with usable,
  editable defaults instead of leaving their effective values unclear. Identify
  native defaults and named presets, preserve authored values, and agree values
  for required scientific inputs that have no native default. No new numeric
  soil defaults are selected by this note. *Candidate 2026-12-07 (display
  only):* native `soil_layers` constructor defaults appear in their controls as
  “native default; not authored” and are written only when the user chooses a
  value. Inputs without a native default are labelled “required; no native
  default”, as are mode-required diffusion inputs (from a transcribed rule checked
  against the live signature and `DIFFUSION_MODES`). Mode-refused inputs are
  marked, and conflicts are kept and flagged. **Still open:** agreeing values or presets
  for the required scientific inputs; none were chosen.
- [ ] **Generate plant objects through controls.** Specify cover, plant diameter
  and species; choose overlap rules and an edge-buffer enable/disable option
  with a buffer size. Follow the surface-generation workflow explicitly:
  **set parameters → generate → visualize the plant layout on the surface →
  adjust parameters → regenerate → save the chosen layout**. Use native
  generation where supported and show realized cover/counts alongside the
  requested settings. Keep the previous successful layout available for
  comparison, marking it stale when settings change. Regenerating with the same
  settings and seed must be reproducible; offer an explicit new random
  realization separately. Make the diameter and cover definitions explicit.
  Verify the path for prescribed plants as well as growing plants; generation
  here creates initial objects and does not advance growth or model time.
- [ ] **Wind process default and label.** The user requests
  `detachment_transport_deposition` as the default wind process and the GUI
  label **Reduced**. Resolve the relationship with the separate reduced
  detachment law below before implementing the label/preset. Existing explicit
  saved choices must remain intact. *Candidate 2026-12-07:* the process-mode
  select shows `detachment_transport_deposition` as **Reduced
  (detachment–transport–deposition)** with its native identifier. When it is
  unset, the native resolver default is shown as “native default; not authored”.
  Per-mode native resolved flags are displayed. New cases do not author the
  value (it is already the native default and is shown as such); saved choices
  are untouched.
- [ ] **Explain “Detachment source.”** Replace or explain this unclear label in
  terms of the rule that computes new sediment lift-off demand, including how
  it relates to process mode and calibration/manual parameter selection.
  *Candidate 2026-12-07:* renamed **Bed entrainment law** (native key
  `detachment_source.mode`), with plain explanations of prescribed lift-off
  rates, the aerodynamic law and the reduced C/u*it law. It explains that the
  Reduced pathway permits several laws and that C/u*it needs both settings plus
  a parameter source. The reduced law is flagged beside the choice when it is
  incompatible with the process mode (transcribed native cross-field rule,
  checked against live choices). Nothing is switched or selected
  automatically.

### Model understanding is part of this work

User direction, 2026-12-06: when a punch-list request seems to assume behavior
different from the model, explain what the current native code does and what
the request appears to expect. Mark inferred expectations and unresolved
support honestly. Record the request without silently changing its scientific
meaning or claiming that an unimplemented GUI feature already works.

Verified distinctions for this list (read-only source inspection):

- GUI Save currently stores named case records and their revisions in
  `/home/okin/MASY/runs/msl-gui-library/library.sqlite3` on the worker. The case's
  YAML documents are stored in its revision payload; uploaded source assets
  live in the library's hash-addressed `blobs/` directory. A name such as
  `test2` is not currently a `cases/test2/` directory. The library root is
  chosen with `--data-dir` when starting the worker, not by a per-case GUI
  directory picker. Export ZIP provides the saved native documents/assets as a
  portable package. Read-only inspection on 2026-12-06 verified the live
  worker's configured directory and the saved `test2` record.
- Current Import accepts a native case directory uploaded from the browser or
  selected by a server-side path under an allowed import root, and creates a
  database-backed case with its documents and source assets. The existing
  directory is retained. This basic conversion already exists; it does not
  establish compatibility with every historical case layout. Current Import
  creates a new case from the supplied native case package; it
  does not selectively merge components into the case presently being edited.
  Partial imports and saved schedule selection are deferred requirements, not
  existing functionality. Case authoring inputs and generated initial objects
  must also be distinguished from importing a simulation's evolved state or
  resuming its checkpoint.
- MAPLE already defaults to `detachment_transport_deposition`
  (`maple/core/parameters/aeolian_process_mode.py`). This process mode disables
  rebound, splash and wind–grain feedback, and deposits particles on impact.
  It permits multiple detachment-source laws. The GUI's unset choice does not
  make the effective native default clear.
- `detachment_source.mode` selects the lift-off demand rule: `prescribed`
  (directly specified rates, the native default), `aerodynamic`, or `reduced`.
  The C/u*it reduced law requires **both** the noncoupled process mode and the
  reduced source. Its parameters can come from calibration or manual entry;
  the source named `prescribed` does **not** mean manually entered C/u*it.
  Renaming only the process dropdown cannot activate that reduced law. See
  [MAPLE's reduced-mode guide](../../MAPLE/docs/user-guide/reduced-detachment-mode.md).
- Source note, 2026-12-07 (read-only inspection of MAPLE `38eb2f7`): native
  validation refuses `detachment_source.mode: reduced` unless
  `aeolian_process_mode.mode` is `detachment_transport_deposition` and a
  `reduced_detachment` block is configured. `coupled_saltation` keeps its own
  requirements, such as the rebound/capture/splash response. Its resolved flag
  `required_detachment_source` still reads `aerodynamic`, but Phase 17
  validation no longer enforces that restriction. The GUI therefore shows
  that flag nowhere and states only the enforced rule.
- SYRUP's `soil_layers` constructor has native defaults for some options, but
  requires layer depths, retention values and evaporation-stress information;
  diffusion inputs also depend on the selected mode. Blank required inputs
  cannot all be filled by revealing existing defaults. Example values are not
  automatically scientific defaults.
- LEAF already has native generation from per-species target cover and canopy
  diameter mean/standard deviation, with overlap allowed or disallowed
  (`leaf/initialization.py`). A zero diameter standard deviation gives a fixed
  size. Cover is measured per-species union cover within a configured tolerance,
  not an exact sum of individual crown areas. Placement currently uses the full
  domain; periodic canopies wrap at its seams. Configurable edge-buffer support
  and its cover/periodic-boundary meaning need to be established. Exposing this
  generator and publishing the generated objects in MSL remain GUI/integration
  work; existing native generation is not proof those GUI paths are complete.
- Native hard-bed support was not audited in this record-only task; it remains
  a support check, rather than a claim that the model already implements the
  requested bed configuration.

## Editing through controls

| Kind of input | Required interaction |
| --- | --- |
| Finite choices, such as boundary type or method | Dropdown or radio buttons with the available native choices |
| Scalar values, such as nx, grid spacing or a threshold | Individual entry field with units, native constraints and a useful explanation |
| Conveniently adjustable continuous values | Optional slider paired with exact numeric/text entry |
| On/off settings | Checkbox or switch with dependent controls |
| Grain classes, soil layers, plants and forcing/event lists | Editable rows or tables with add/remove/reorder controls where the native semantics permit |
| Files and data sources | File/asset selectors with explicit native role, units and orientation controls |
| Optional values | Explicit enable/clear/use-native-default controls, without needing to delete a YAML key by hand |

All settings needed by a supported workflow must be editable this way. An
"Advanced" section may organize less common parameters; it also uses controls.
A JSON text area is not a completed editor for boundaries, a layer definition
or an entire model block. Sliders do not impose new scientific bounds, silently
round exact entries or clamp a value the native model would accept.

Choice lists and field metadata must correspond to the configured native source
version and owning adapter. Show all applicable choices for that setting.
Where a relevant native choice is incompatible with the current mode, dependent
values or execution profile, explain the restriction beside the choice; do not
invent choices or silently select another one. The reduced manual-parameter
editor has no unused u*ft input; other native wind paths expose the parameters
they actually use through their controls.
Engineering budgets, numerical controls and physical inputs keep their distinct
units, meanings and provenance.

Selecting a method reveals its associated fields. For boundaries, the selector
must also expose any required native boundary data; a type dropdown alone does
not replace those inputs. Changing a method must preserve a recoverable prior
configuration and produce a structurally native draft. Missing required inputs
are flagged by validation and never filled by guesses. Native defaults must be
identified as such.

## Optional YAML inspection

Provide **Show YAML** or **Show parameter block** for the relevant panel, with
the current values and validation findings. Viewing is read-only by default.
An explicitly selected advanced raw editor may remain available, but no normal
supported task may depend on it. Structured controls and the optional native
view refer to the same authored inputs; they cannot become separate competing
configurations. If raw editing is enabled, validate and synchronize it before
claiming the controls, preview or saved revision reflect it.

Preserve unedited documents and unrecognized imported content. Unsupported
schema fields require a visible adapter/coverage gap and retained original data;
directing the user to edit a raw block does not close that gap. Retain the
existing native parsing, reference, source and compatibility checks.

## Choose, inspect, adjust, regenerate

The normal design loop is:

1. Select an option and enter its parameters through controls.
2. Select **Generate/Preview** to evaluate the current draft through the native
   generator, importer or supported diagnostic path.
3. Inspect the relevant map, cross-section, timeline or summary, with units and
   the settings used to produce it.
4. Adjust values and select **Regenerate**. Keep the prior successful result
   available for comparison; identify results that no longer match the draft.
5. Save the chosen inputs as a named case/revision or a separate variant.

A choice such as **Δ elevation** needs its exact native meaning, value and units
beside the control. Show its effect using an appropriate native preview when
available. An option whose effect only exists during simulation needs an
explicit supported trial-run action and its results. A static terrain preview
must not imply that it evaluated a runtime-only option. Trial jobs belong to
the run controls, resource policy and provenance, with their capability stated.

Keep the seed unchanged when comparing parameter changes. Provide a separate
**New random realization** action when randomness is supported. It visibly edits
the owning authored seed (for MAPLE terrain, the case seed) and saves that value
with the revision and generation recipe; there is no hidden GUI seed. Repeated
regeneration starts from the saved source inputs and selected recipe; it must
not unintentionally apply a transform
again to an already transformed preview. Original uploaded inputs remain intact.

Tie each result to the draft/revision, relevant settings, source assets, native
source identity and sampling used to generate it. Retain these identities when
a generation result is saved; failed regeneration must not relabel an older
image as the new result. Indicate whether the display is sampled. Expose the
applicable time, memory, cell and output allowances. Keep generation bounded
and explicit rather than starting repeated expensive work on slider motion.
Previewing inputs never changes a running landscape or checkpoint.

## Browsing and loading previous work

Provide a persistent library across the relevant workspaces. Cases and
schedules are named, reusable objects with independent versions. Calibration
reports, manual parameter sets, resource presets, run/attempt records and output
recipes also belong in this browsing and reuse design as their phases arrive.

Users must be able to search/filter, inspect details, open/load, duplicate and
choose an earlier version without navigating worker filesystem paths. Show
names, dates, mode, location and enough context to distinguish variants. Loading
fills the controls and native view from the selected saved inputs; it does not
start a simulation. Edits to an earlier version create a new revision/variant
and preserve the original and its parent lineage. Record the loaded version as
the parent of those edits, including a same-case new revision; publishing that
new head still checks the current head for concurrent changes.

Save/load schedules through the scheduler table and timeline, including event
order, forcing references and the selected native schedule meaning. Users can
reuse a saved schedule with a compatible case. Revalidate the pairing rather
than silently resizing the case, changing time semantics or dropping events.
Do not require CSV/YAML block editing for supported schedule authoring.

A run retains the exact case and schedule versions, calibration/parameter
identities and effective resources used. Opening an old run shows those inputs
and its outputs. Starting a variant and resuming physical state are separate
actions: loading saved settings does not migrate a checkpoint, change sources
or replay completed work. Changed inputs must not inherit an invalid current
calibration binding; retain the original evidence and history without refitting.

## Current implementation and remaining work

This audit describes the current [Phase 1 implementation](gui_phase1.md), not a
new runtime, scheduler or preview qualification.

The 2026-12-05 forms baseline is qualified as recorded in gui_phase1.md.
The table also identifies 2026-12-07 candidate additions; those remain pending
independent acceptance. Source assertions alone do not prove browser behavior.

| Area | Implemented | Remaining gaps |
| --- | --- | --- |
| Native choice metadata | `GET /api/metadata` reads choices and dataclass field descriptions from the clean committed MAPLE snapshot (BoundaryKind, `_VALID_TOPOGRAPHY_BASES`, base sections from `TopographySpec` annotations, process/detachment modes, topographic-wind model/filter/spectral/update-policy sets, vegetation sources, `SURFACE_EDGE_POLICIES`, `GeometrySpec` defaults, import formats/row orders/units/labels, `value_kind` and per-kind units from `case_import._UNIT_TABLES`, transform registry with `_need_int` integer hints) and SYRUP (`soil_layers` signature, `DIFFUSION_MODES`, `BOTTOM_DRAINAGE_MODES`, per-parameter L / L−1 / scalar shapes transcribed from the native docstring and checked against the live signature). A default factory that fails is reported as "native default unavailable", never as `None`. Missing/drifted definitions are gaps; failure returns `available:false` with a Retry button, never a remembered list | LEAF trait catalogues retain generic controls; the candidate adds a dedicated native population designer. Other `model.yaml` sections have no choice adapter. Dataclass "required" means constructor-required; cross-field rules remain native-validation-only |
| Choices and nested inputs | Select controls for boundaries, surface edge policy, wind process/detachment, update policy, vegetation source, base forms, import format/row order/units/value kind, value units filtered by the effective value kind (an incompatible current value is shown and kept, never cleared), SYRUP diffusion mode/bottom drainage. Every optional boolean is a three-state select: not set (native default shown when known) / true / false. Typed list editor for number, string (e.g. `columns`), boolean, nested and mixed lists with add/delete/reorder and explicit append type; unset native list/dict fields offer Create empty list / Create group. Soil retention parameters offer per-layer (L) values, diffusivity/conductivity per interface (L−1), stress/factor/coefficient scalar only; collapsing a list asks for confirmation listing the dropped values and keeps the full list restorable; conflicting diffusion fields are flagged, not removed | Reduced-wind values stay in the existing manual/calibration workflow. Value types MSL cannot map to one control get an explicit type choice |
| Clear/default and lists | Structured `remove`, `insert`, `move` edits with optional `expect` stale guard; legacy `{file,path,value}` unchanged. Remove under an absent mapping parent is a no-op; contradictory paths are refused. Edit paths up to 35 levels (the document depth limit). Lists, tables, generic groups, class maps and stratigraphy class maps are paginated (25 per page, go-to-index, unapplied values on other pages are kept and counted); table columns come from the schema plus keys on the current page. Groups nested deeper than 4 levels open in a bounded drill-down view with breadcrumb and return | Masks have no dedicated widget (generic controls) |
| Terrain | Native base selector and per-base parameter fields, additional surface components, perturbation, other topography fields, empirical elevation import (uploaded source selector, source settings, transform steps), seed field and explicit New random realization. Transform steps show effective values for both native forms (flat step keys and resolved `parameters`, where `parameters` wins); edits write the effective location, “Use native default” removes both locations atomically with guards, shadowed and unknown keys are shown, and an invalid enum value is shown as “not a native choice”. One prior successful preview kept for comparison; the seed shown is the one the native resolver reports for the exact submitted files; failures keep the last success marked as such | Comparison is numeric summary + map toggle, not a difference map. No saved preview artefacts. No transform physics in MSL |
| YAML | YAML tab read-only by default with explicit advanced edit toggle, synchronized through the existing parse/render path. No supported field requires YAML | — |
| Cases | Versions dialog: paginated (20/page) metadata read in one transaction, per-row verified integrity (ok / content changed / asset missing / unreadable) so a damaged head does not hide intact versions (opening a damaged case offers the version list), read-only inspection of an exact saved version, Open latest, Open as new variant (new case, parent case/revision/revision_id plus the source revision's lineage under `parent.lineage`; default name truncated to the 160-character limit; bindings carried because inputs are identical; later edits invalidate them via the normal save path) | Same-case publication from an older version is intentionally not offered (variant only) |
| Schedules | Candidate: ordered wind/rain controls, validation, visible Save, immutable versions, old-version reload, event-subset import, native JSON import/export and exact case attachment through the existing DenseSchedule validator | Daily/calendar/interevent/growth scheduling, job submission and realized-time timeline/monitoring remain separate qualification work |
| Other reusable work | Calibration and manual parameter libraries have an initial implementation | Apply the same browsing/loading/history design to presets, runs and output recipes as their phases arrive |

The qualified baseline covers typed controls, native metadata, terrain iteration and case versions. The independently reviewed 2026-12-07 update adds the listed punch-list controls and the sequential schedule library. Daily/growing-plant scheduling, run setup/restart, monitoring and results remain outside this authoring update.

Acceptance is demonstrated with actual user workflows: create/configure a case
without writing YAML or JSON; inspect the corresponding native block; change
parameters and compare native results; save, close and reload identical inputs;
open an older version and save a variant without altering a prior run. In
Phase 2, also save/load/reuse a schedule through controls and verify its resolved
native meaning. Unsupported previews, adapters and execution profiles remain
explicit; a raw editor is not evidence that a supported workflow is complete.


## Full punch-list revision — 2026-12-21

[Calibration and GUI review guide](gui_calibration_review.md) records the new
controls and current boundaries. The native plant buffer now keeps each entire
crown inside the nonperiodic edge inset (user clarification); cover remains
full-domain and periodic axes keep wrapping. Its disabled path preserves legacy
seeded arrays, reports and provenance exactly. Existing calibration summaries,
case-derived editable campaign/grain controls, durable dedup/provenance and
external MATLAB COMSALT setup/turbulence are implemented for review. Native
COMSALT campaign availability and standalone report application remain explicit
upstream compatibility gaps; no dirty source or fake report is substituted.
All earlier delivered case/schedule/library/unit/default/hard-bed/reduced-wind
controls are retained. Later production run/restart/results GUI phases remain
separate work. No actual calibration campaign or production simulation was
launched during this revision.
