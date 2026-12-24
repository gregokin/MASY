# Current delivery — 2026-12-21

The [GUI review guide](gui_calibration_review.md) records delivered controls and
[standalone COMSALT setup](standalone_comsalt_setup.md) explains the external
dependency. The case/schedule/library punch-list controls are implemented for
review, including native **whole-crown** buffering at nonperiodic edges with
full-domain cover and unchanged periodic wrapping. Existing calibration browsing,
case-derived model/grain controls, saved requests, deduplication/provenance,
MATLAB/main setup and explicit turbulence controls are implemented.

Two upstream gaps remain explicit: committed MAPLE native COMSALT campaign
support, and native application of standalone COMSALT reports. Neither is
replaced with dirty source or a fake legacy report. Scientific soil inputs
without native defaults are marked required rather than assigned invented
presets. Production run/restart/results GUI phases remain separate work.
No actual calibration, transport, growth or GPU campaign was launched for this
engineering revision. Original historical requirements and audits follow.

# MSL interaction design

User direction, 2026-12-05: MSL edits native model inputs through ordinary GUI
controls. Users can optionally inspect the corresponding YAML. They can inspect
results, adjust settings and regenerate where supported, and browse and reload
their previous work. This requirement applies across all five GUI phases and
model modes. It strengthens the existing Phase 1 foundation; the gaps below are
implementation work, not features already delivered by this design document.

## Calibration choice — 2026-12-18

User requirement: offer **Use an existing calibration** and **Run a new
calibration for this case** as explicit choices in the wind-parameter workspace.
This section records required interaction; launching campaigns is not yet an
implemented GUI capability.

- [x] **Browse existing calibrations.** Show grain diameters in µm, all grain
  classes and mixture fractions where present, the reference model and relevant
  physics settings, model/source versions, creation date, completion/usability
  status, fitted parameters and available validity evidence. Support filtering
  by model and grains, with a details view of the original report and provenance.
  Show missing historical metadata as unknown; never infer it from a filename.
  Distinguish the detailed reference model that generated the measurements from
  the reduced model/closure to which the fitted parameters apply.
- [x] **Check and use the selected result.** Make applicability to the current
  case visible using the owning native report/application checks. Matching a
  grain diameter or model label alone does not establish compatibility. An
  accepted applicable result can be reused without fitting again; a changed
  case, conflicting grains, source/schema drift or missing evidence must remain
  explicit. Preserve old reports, case revisions and prior application records.
- [x] **Configure a new calibration through controls.** Provide model selectors
  and editable grain rows, plus controls for the supported native campaign
  settings and engineering limits. Default the grain classes, diameters,
  fractions and applicable density/material settings from the current case or
  visible draft, identifying that source. Resolve the reference-model default
  from the case's applicable physics or recorded calibration provenance where
  the native mapping is verified. Show both the reference model and the target
  reduced closure; if a required reference choice cannot be resolved, require a
  selection rather than guessing. Show only verified supported choices and
  explain unavailable alternatives. No YAML/JSON block entry is required.
- [x] **Keep calibration settings and the case distinct.** Let users override
  the proposed model and grains, with a visible **Match current case** action to
  restore case-derived values. A calibration-only grain or model change must
  not silently edit the case. Explain when the resulting report would not apply
  to the unchanged case. At launch, retain an immutable resolved request and
  case/draft snapshot identity; later case edits do not change that campaign.
- [x] **Reuse before starting computation.** Check the full resolved request
  fingerprint for a completed usable calibration or a matching active job.
  Offer reuse/open-job actions before an explicit new launch; a deliberate
  repeat is a separately recorded attempt. Grain size and model name alone are
  not a deduplication key. Keep requested/effective settings, native sources,
  artifacts, progress, failures and completion evidence with the result.

Native distinction verified from committed MAPLE source on 2026-12-18: the
calibration adapter in both the GUI's reviewed MAPLE `2ff2477` and local committed
HEAD `dda5903` requires `coupled_saltation` with an `aerodynamic` detachment source.
It measures the detailed wind reference used to fit the reduced parameters; a
case already selecting the reduced C/u*it law cannot simply use that law as its
own reference. A calibration "for this case" derives the supported campaign's
relevant inputs from the case; it does not mean automatically running its full
landscape/schedule. MAPLE's native standard-flat preset supports grain classes
and mixture fractions; use its validation and generated fixture. Its generic
grain default must not override the case-derived GUI default. Any additional
reference-model choice needs verification against the configured committed
native path; uncommitted development does not establish GUI support.

The current GUI registers, inspects and checks/applies existing reports. Rich
grain/model summaries and the complete new-campaign editor/launcher above remain
implementation work. See [calibration management](gui_design_plan.md#reduced-wind-calibration-management)
for request/result identity, native applicability and execution requirements.

## COMSALT calibration option — 2026-12-21

User requirement: offer COMSALT calibration for selected cases to obtain
**u*it (m/s)** and **C (dimensionless)** for the reduced model. The user clarified
that **both implementations are required**, as separate selectable engines:

1. **COMSALT — MAPLE native implementation.** Use MAPLE's qualified native
   COMSALT route and its owning measurement/fit/application adapters.
2. **COMSALT — standalone program.** Use a separately configured standalone
   executable/source version and an explicit input, measurement/fit and result
   adapter qualified for that version.

Both engines use the existing/reuse versus new-campaign interaction above.
Select the engine for each campaign; offering both does not automatically run
two campaigns or make recalibration mandatory for every model run.

- [x] **Choose the COMSALT engine and target cases.** Provide both labelled
  engine choices above and case/revision selectors. Show implementation/version,
  adapter support and availability for the selected worker. Each engine needs
  its own qualified adapter; keep unavailable choices visible with their actual
  reason. Do not silently substitute one engine for the other.
- [x] **Locate and check an external standalone installation.** COMSALT itself
  must not be included in the MSL Git repository: no vendored program source,
  binaries, distribution archives or copied runtime trees. Track MSL's own
  adapter, setup instructions and provenance metadata only. Assume the user has
  obtained Jasper's complete ZIP and extracted it outside MSL, retaining the
  supplied structure and supporting files. Present two setup fields:
  **MATLAB command** (auto-detected, with a Browse override) and **COMSALT
  main.m** (file selector). Infer the program/working folder from the entry
  script and supported distribution layout, resolve the real location outside
  the MSL checkout, and show the worker/machine name. Installation location and
  version/content provenance are derived checks rather than additional required
  user fields. Check the adapter's required files, supported program
  version/content identity and
  runtime dependencies before enabling a standalone campaign. Presence of a
  similarly named folder or a PATH entry alone is insufficient. Show actionable
  missing/incompatible reasons, **Browse main.m**, **Installation
  instructions** and **Check again** controls. The original distribution is
  MATLAB code; verify the chosen release's MATLAB requirements rather than
  assuming a compiled executable or Octave compatibility. Use the
  [standalone setup guide](standalone_comsalt_setup.md), including acquisition,
  runtime setup, external folder layout and configuration steps. For remote
  operation, installation is on the calibration worker, not inferred from the
  browser computer. Missing COMSALT disables only new standalone launches;
  existing reports remain browsable and other qualified engines remain usable.
  A check or page load does not download, install or run a calibration. Keep
  program files out of case exports/distributions; versioned external manifests
  and content hashes bind jobs without importing COMSALT into MSL's Git objects.
  Include that exclusion in future packaging/publication checks.
- [x] **Standalone MATLAB turbulence on/off.** In the standalone COMSALT
  calibration settings, provide a **Turbulence: On / Off** control. This is a
  campaign physics setting, separate from the MATLAB-command/main.m setup
  fields. Map the selected value to the actual setting supported by Jasper's
  supplied distribution; inspect the ZIP/main.m and verify that mapping before
  enabling it. Do not invent a MATLAB variable name or a scientific default.
  Show the effective value before launch and record it with the input snapshot,
  report, u*it/C result, relevant random seed and calibration-library summary.
  Include the value in request fingerprints: turbulence-on and turbulence-off
  campaigns are distinct requests even when other settings match. Old reports
  without this evidence show **unknown**, rather than an assumed on/off value.
  This request applies to standalone MATLAB COMSALT; do not imply the native
  MAPLE COMSALT route supports turbulence until its owning implementation does.
- [x] **Use case-specific inputs.** Default grains, complete mixture fractions
  and relevant material, air, response and wind-physics settings from each
  selected case, with diameters displayed in µm. Show the resolved calibration
  setup and any proposed overrides before an explicit launch. Bind the job to
  an immutable input snapshot and its parent case/revision. Calibration setup
  must not silently change the production case, flatten its terrain, discard
  its plants/water or substitute another reference model. Unsupported case
  features need a clear native refusal or a separately chosen, explicitly
  described derived fixture whose differences remain in the provenance.
- [x] **Measure and fit through the owning tools.** Use the selected COMSALT
  engine and its supported calibration adapter. Determine the impact
  sustainment threshold using the declared native protocol, then fit C to the
  accepted settled transport-flux evidence for the target reduced law. Show the
  threshold bracket, wind/mixture range, flux definition, fit/uncertainty evidence
  and usability/refusal reasons. u*it is distinct from the fluid initiation
  threshold u*ft; neither a fluid threshold nor an arbitrary flux-curve intercept
  may silently replace it. A failed, incomplete or unusable campaign does not
  automatically produce an accepted pair of values.
- [x] **Preserve provenance and avoid duplicate work.** Tag results as COMSALT
  calibrations with engine/source/algorithm versions, exact resolved inputs,
  protocol, native report schema, artifacts and status. Include the reference
  engine, implementation/version and all calibration-relevant settings in the
  request fingerprint. A result or active job from one engine is not an exact
  request match for the other; keep their report identities distinguishable.
  Reuse an accepted matching result or open a matching active job before
  offering a fresh campaign. Several selected cases may share one result only
  when the native applicability and request rules support that reuse.
- [x] **Apply only through a supported path.** Preview compatibility with the
  intended reduced case and retain its activation-policy meaning. Bind the
  accepted report and parameter values to a new case revision through the
  owning application/validation path. An unsupported COMSALT report must remain
  visible as retained evidence; do not relabel it as a legacy report or silently
  copy its numbers into a manual set and claim verified calibration provenance.

Read-only support check, 2026-12-21: local MAPLE HEAD remains `dda5903`. A native
candidate dispatches `particle_transport.routing_model: comsalt_mean_profile`
through `experiment/comsalt_calibration.py` and the shared COMSALT scheduler,
with a distinct `maple-detachment-calibration-comsalt-native-v1` report containing
`impact_threshold_m_s` and `coefficient_c` where supported/usable. Its source and
the dispatch/report changes are uncommitted; the configured reviewed GUI source
does not include them. The candidate currently requires a dry, bare environment
and applies its native case/frame admission checks. This is source evidence,
not acceptance for arbitrary MSL cases or a completed numerical qualification.
The current `apply-calibration` reader still accepts only v8 `standard-flat`
reports, so native COMSALT report/application integration is a concrete remaining
prerequisite. No standalone COMSALT adapter was verified in this check. No
calibration campaign, simulation, GUI update or native source change is performed
by recording this requirement.

## Next GUI session punch list — 2026-12-06

Status: implemented for review in the isolated December 2026 GUI revision. The
items below retain the original requirements; the current delivery is described
in [the review guide](gui_calibration_review.md). The December 22 revision adds
compatible editable starting inputs under the superseding user direction below;
their sources and limits are recorded in [starting values](gui_starting_defaults.md).
The original case library, old runs and source locks are retained.

- [x] **Integrate MAPLE's new default u*ft support (2026-12-08).** The user
  reports that MAPLE now includes u*ft support as its default. Bring MASY and
  MSL into line with the verified committed native behavior, including MAPLE
  parameter-file bindings, applicable GUI controls, effective-default display,
  manuals and parameter/calibration provenance. Expose u*ft when the selected
  native policy uses it, alongside the applicable u*it and C controls; retain
  the rule against confusing unused fields. Reconcile the earlier impact-only
  guidance explicitly with the new native default. Verify the actual API,
  initiation/continuation semantics and any restart-state requirements during
  implementation. Preserve historical cases, calibrations and locked runs;
  no automatic upgrade or recalibration. This entry records future work only;
  no MAPLE/MASY implementation or GUI rollout is performed by this note.
- [x] **Visible Save while editing.** Provide an obvious, readily reachable
  **Save** button while working on cases, schedules and other editable
  workspaces. Show unsaved changes, saving progress and confirmed saved status;
  preserve prior versions and do not launch a run as a side effect of saving.
  Cases already have a top-toolbar Save button (and Ctrl/Command+S), so check
  its discoverability and visibility while scrolling/changing panels and on
  laptop layouts. Extend the same explicit save interaction to schedules and
  other editors as those workspaces are implemented.
- [x] **Choose the save directory.** Let the user choose the directory where
  cases/projects are saved through GUI controls, and show the resolved location
  clearly. Identify which machine owns the directory (local PC or remote
  worker). Explain the relationship between the library location, case name,
  saved revisions and any native case-folder/export destination; selecting a
  download location alone does not configure subsequent case saves. Preserve
  existing cases and their referenced assets when changing destinations.
- [x] **Import existing case directories into the database (2026-12-07).**
  Provide a clear route from an existing folder such as `cases/xxx` to a named
  case in the MSL library, from either the local computer or the worker.
  Preserve the original folder, copy the authored inputs and required source
  assets, record their origin, and report missing files or unsupported formats
  before claiming a successful conversion. The existing whole-case Import
  already provides a basic directory-to-library route for supported native
  layouts; check discoverability and compatibility with representative existing
  cases, and identify any additional format/migration support needed. This is
  distinct from importing components into an open case or resuming a run.
- [x] **Import selected portions of other cases.** Into the current case,
  import landscape, soils, plants, a complete schedule, or selected schedule
  events/blocks. Choose the source case/revision and components through controls,
  preview the changes, and preserve unselected parts of the target case. Include
  required source assets and record the donor case/revision and imported
  components as provenance. Check geometry, coordinate/unit, grain-class,
  soil-layer and species dependencies; expose shared-seed dependencies rather
  than silently changing unrelated generated components. Make replacement or
  schedule insertion/append explicit. Schedule-component import belongs with
  the Phase 2 scheduler and reusable schedule library.
- [x] **Grain diameters in µm.** Show and accept particle grain diameters in
  micrometres, converting to/from native units while preserving physical sizes
  and saved-case interpretation.
- [x] **Hard bed beneath sediment.** Add controls to specify a hard/non-erodible
  bed under the sediment. Verify the owning native representation and any
  upstream work needed. Keep sediment erodibility distinct from the water
  profile's drainage/impermeability settings; do not silently equate them.
- [x] **Visible Soil & water defaults.** Populate the controls with usable,
  editable defaults instead of leaving their effective values unclear. Identify
  native defaults and named presets, preserve authored values, and agree values
  for required scientific inputs that have no native default. No new numeric
  soil defaults are selected by this note.
- [x] **Generate plant objects through controls.** Specify cover, plant diameter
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
- [x] **Wind process default and label.** The user requests
  `detachment_transport_deposition` as the default wind process and the GUI
  label **Reduced**. Resolve the relationship with the separate reduced
  detachment law below before implementing the label/preset. Existing explicit
  saved choices must remain intact.
- [x] **Explain “Detachment source.”** Replace or explain this unclear label in
  terms of the rule that computes new sediment lift-off demand, including how
  it relates to process mode and calibration/manual parameter selection.

### Model understanding is part of this work

User direction, 2026-12-06: when a punch-list request seems to assume behavior
different from the model, explain what the current native code does and what
the request appears to expect. Mark inferred expectations and unresolved
support honestly. Record the request without silently changing its scientific
meaning or claiming that an unimplemented GUI feature already works.

Historical model-understanding notes from the 2026-12-06 read-only audit (see the current delivery above):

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

Status after the 2026-12-05 forms implementation and its source-review
correction (candidate; pending Root tests and real-browser checks — not yet
accepted). Source assertions in tests do not prove browser behaviour.

| Area | Implemented | Remaining gaps |
| --- | --- | --- |
| Native choice metadata | `GET /api/metadata` reads choices and dataclass field descriptions from the clean committed MAPLE snapshot (BoundaryKind, `_VALID_TOPOGRAPHY_BASES`, base sections from `TopographySpec` annotations, process/detachment modes, topographic-wind model/filter/spectral/update-policy sets, vegetation sources, `SURFACE_EDGE_POLICIES`, `GeometrySpec` defaults, import formats/row orders/units/labels, `value_kind` and per-kind units from `case_import._UNIT_TABLES`, transform registry with `_need_int` integer hints) and SYRUP (`soil_layers` signature, `DIFFUSION_MODES`, `BOTTOM_DRAINAGE_MODES`, per-parameter L / L−1 / scalar shapes transcribed from the native docstring and checked against the live signature). A default factory that fails is reported as "native default unavailable", never as `None`. Missing/drifted definitions are gaps; failure returns `available:false` with a Retry button, never a remembered list | LEAF catalogue/population have no schema adapter (generic controls). Other `model.yaml` sections have no choice adapter. Dataclass "required" means constructor-required; cross-field rules remain native-validation-only |
| Choices and nested inputs | Select controls for boundaries, surface edge policy, wind process/detachment, update policy, vegetation source, base forms, import format/row order/units/value kind, value units filtered by the effective value kind (an incompatible current value is shown and kept, never cleared), SYRUP diffusion mode/bottom drainage. Every optional boolean is a three-state select: not set (native default shown when known) / true / false. Typed list editor for number, string (e.g. `columns`), boolean, nested and mixed lists with add/delete/reorder and explicit append type; unset native list/dict fields offer Create empty list / Create group. Soil retention parameters offer per-layer (L) values, diffusivity/conductivity per interface (L−1), stress/factor/coefficient scalar only; collapsing a list asks for confirmation listing the dropped values and keeps the full list restorable; conflicting diffusion fields are flagged, not removed | Reduced-wind values stay in the existing manual/calibration workflow. Value types MSL cannot map to one control get an explicit type choice |
| Clear/default and lists | Structured `remove`, `insert`, `move` edits with optional `expect` stale guard; legacy `{file,path,value}` unchanged. Remove under an absent mapping parent is a no-op; contradictory paths are refused. Edit paths up to 35 levels (the document depth limit). Lists, tables, generic groups, class maps and stratigraphy class maps are paginated (25 per page, go-to-index, unapplied values on other pages are kept and counted); table columns come from the schema plus keys on the current page. Groups nested deeper than 4 levels open in a bounded drill-down view with breadcrumb and return | Masks have no dedicated widget (generic controls) |
| Terrain | Native base selector and per-base parameter fields, additional surface components, perturbation, other topography fields, empirical elevation import (uploaded source selector, source settings, transform steps), seed field and explicit New random realization. Transform steps show effective values for both native forms (flat step keys and resolved `parameters`, where `parameters` wins); edits write the effective location, “Use native default” removes both locations atomically with guards, shadowed and unknown keys are shown, and an invalid enum value is shown as “not a native choice”. One prior successful preview kept for comparison; the seed shown is the one the native resolver reports for the exact submitted files; failures keep the last success marked as such | Comparison is numeric summary + map toggle, not a difference map. No saved preview artefacts. No transform physics in MSL |
| YAML | YAML tab read-only by default with explicit advanced edit toggle, synchronized through the existing parse/render path. No supported field requires YAML | — |
| Cases | Versions dialog: paginated (20/page) metadata read in one transaction, per-row verified integrity (ok / content changed / asset missing / unreadable) so a damaged head does not hide intact versions (opening a damaged case offers the version list), read-only inspection of an exact saved version, Open latest, Open as new variant (new case, parent case/revision/revision_id plus the source revision's lineage under `parent.lineage`; default name truncated to the 160-character limit; bindings carried because inputs are identical; later edits invalidate them via the normal save path) | Same-case publication from an older version is intentionally not offered (variant only) |
| Schedules | Scheduler remains Phase 2 work | Native table/timeline controls and a persistent versioned schedule library |
| Other reusable work | Calibration and manual parameter libraries have an initial implementation | Apply the same browsing/loading/history design to presets, runs and output recipes as their phases arrive |

Next implementation order: establish reusable typed controls/native choice
metadata; replace boundary and terrain block editors; cover sediment, soil,
plants and other nested fields with tables and conditional controls; add
regenerate/compare and case-version browsing. Phase 2 includes reusable
schedule authoring and its library. This does not delay recording the shared
object/version design until Phase 2.

Acceptance is demonstrated with actual user workflows: create/configure a case
without writing YAML or JSON; inspect the corresponding native block; change
parameters and compare native results; save, close and reload identical inputs;
open an older version and save a variant without altering a prior run. In
Phase 2, also save/load/reuse a schedule through controls and verify its resolved
native meaning. Unsupported previews, adapters and execution profiles remain
explicit; a raw editor is not evidence that a supported workflow is complete.


## Starting defaults — superseding user direction, 2026-12-22

New users should be able to start without detailed parameter knowledge. New
cases must contain reasonable, mutually compatible editable values for all
supported nonterrain settings, including soil/water, applicable plant inputs,
model choices, forcing and engineering limits. Terrain can be the main setup
choice. Use the accepted SYRUP JORN/MOAB work for soil defaults and existing
native configurations for other inputs; validate complete starter cases in all
five modes. Do not leave required soil or species sections empty.

Do not label each default's origin or require users to choose/acknowledge a
preset before proceeding. Default values appear naturally in the controls.
Document source choices and provenance in the documentation and retain the
internal records needed for reproducibility. This supersedes earlier requests
in this document for default-origin badges, source callouts and mandatory
named-preset explanations in normal setup. The explicit calibration library
still supports choosing and inspecting existing calibrations. Preserve existing
saved cases; apply starting defaults to new cases and explicit reset actions.
Continue short parameter help and clear feedback on actual invalid choices.

## Next GUI revision — review feedback, 2026-12-21

- [x] **Default surface edge policy to Closed in new GUI cases.** Author
  `geometry.surface_edge_policy: closed` explicitly in new GUI templates;
  preserve existing cases and their effective settings. The verified native
  default remains `follow_transport`. Here `closed` prevents creep and
  avalanching from redistributing sediment across outer domain edges; transport
  boundary settings are separate. Show the distinction between the GUI template
  default and the native default when a field is absent. Implemented in new
  templates; existing cases and the native default remain unchanged.
- [x] **Show the actual native error when terrain preview fails.** The banner
  “Native MAPLE resolution must pass before terrain preview” means the native
  case-package resolver failed before terrain generation. Its response already
  contains the underlying error in `findings`, but the current frontend keeps
  only the generic reason when preserving the last successful preview. Display
  the specific error and affected field for the failed submitted draft, with
  access to its validation findings. Keep the last successful image clearly
  marked as an older result. A failed preview must not discard the draft or
  silently change parameters to obtain a result. Implemented with full findings,
  native status, links to controls and explicit older-result labels.

## Validation feedback — user review, 2026-12-22

- [x] **Explain every blocking combination in the GUI.** Lead failed validation
  and preview results with the actual blocking findings, rather than only
  “Native MAPLE resolution must pass.” For each finding show the affected
  controls and current values, why their combination is refused, which
  operation it blocks, and the supported ways to resolve it. Link to the
  corresponding form controls; optional native details/YAML remain secondary.
  Show all blockers, with warnings and informational findings visually distinct.
  Surface known conflicts while editing when the owning native checks support
  that operation. Preserve the native validator as authority; do not invent a
  parallel set of scientific compatibility rules or silently change settings.
- [x] **Make the planar-base/boundary conflict actionable.** For the reported
  GUI case, explain that a planar hard bed rising along Y conflicts with
  periodic Y transport boundaries: wrapping would connect different heights.
  Offer the relevant boundary, slope-angle and slope-direction controls, with
  the implications of each choice. Changing the closed surface-edge policy
  does not resolve this particular conflict. Required prescribed-inflow inputs
  must remain visible when that boundary option is chosen.
- [x] **Preserve native distinctions between terrain representations and
  processes.** The inspected current Stream3 input case uses periodic MAPLE X/Y
  boundary fields, closed surface edges, and an imported fixed-base raster.
  MAPLE's inspected fixed-base validator accepts an imported raster on a
  periodic axis and records its wrap-seam diagnostic, whereas an analytic
  planar base is refused if it varies along that axis. A slope plus a hard bed
  is therefore not, by itself, an invalid combination. Explain this distinction
  without suggesting a raster conversion as a way around validation. Show
  SYRUP's separate footprint/outlet conditions under water settings; do not
  describe those as MAPLE prescribed transport boundaries.
- [x] **Explain missing inputs and result freshness.** Translate errors such
  as the missing `soil_layers.depth_edges_m` argument into a required-field
  message in Soil & water, explaining boundary depths in metres, the initial
  zero and increasing order, and the resulting layer count. Do not fabricate
  soil properties or depths. Identify whether MAPLE terrain resolution,
  SYRUP soil setup or LEAF species setup failed, rather than implying every
  finding prevents the same operation. Bind displayed findings to the
  submitted draft identity and visibly mark older results; a previously
  missing latitude must not appear as a current error after that input has
  changed without an explicit outdated indication.

Implemented with native field extraction, targeted explanations for verified
combinations and explicit fallback to native details for unknown rules. This is
not an independent scientific validator. The inspection used the
Stream3 control's `full_inputs_01_LOCAL_ONLY/case/case.yaml` under
`agent_handoffs/tasks/shallow_null_pair_20261221/`, the saved GUI `test3` case,
and the configured MAPLE fixed-base validation source. No model boundary,
saved case, running source, process or native validation rule was changed.

## Soil controls, presets and planar detrending — 2026-12-22

- [x] **Provide one-sentence help for every supported parameter.** Put a short
  plain-language explanation beside each parameter label via a hover/focus
  tooltip and a labelled help/info button that also works by click, keyboard
  and touch. Explain the parameter's native meaning and relevant units or
  effect; describe important interactions where that is the useful one-sentence
  explanation. Keep units, required status and blocking errors visible in the
  form rather than relying on hover. Derive or verify the wording against the
  owning native documentation/source, and offer a longer documentation link
  when needed. Do not substitute a raw schema key for an explanation.
- [x] **Use numeric-only soil depth controls.** Replace the generic type/value
  chooser for `soil_layers.depth_edges_m` with a table of decimal depth fields
  in metres below the surface. Integers such as `0` are valid numeric inputs;
  users do not choose a programming data type. Provide add/delete controls,
  explain the required initial zero and strictly increasing boundaries, and
  show layer thicknesses/count. Diagnose malformed imported values without
  silently converting strings, booleans or nulls into valid depths. Keep all
  native requirements and synchronized YAML.
- [x] **Prefill Soil & water from the JORN/MOAB work in SYRUP.** Populate the
  supported numeric and option controls directly using versioned JORN/MOAB
  settings; keep all values editable and source notes in documentation.
  Record the exact source files, hashes, model version, units and subsequent
  edits internally. Reuse saved settings without running a calibration and
  keep the two sites' retention/conductivity profiles distinct. A preset change
  must be reviewable and preserve existing edits and saved cases until applied.
  Keep fitted coefficients, texture-derived properties, user-selected changes
  and scenario initial water separately identified in the provenance. Check
  the selected layer geometry against actual soil/hard-bed support through
  the native path; do not silently truncate or stretch a 30 cm profile.
  Source records verified while recording this request:
  - `SYRUP/docs/subsurface_hydrology/joint_d_stress_calibration/report.md`
    records the shared JORN/MOAB dry-period fit of diffusion coefficient and
    evaporation stress; this is calibration, not held-out field validation.
    Its complete frozen configurations retain their original soil-property
    assumptions. Document that historical configuration distinctly from later
    selected defaults; do not add default-provenance callouts to the forms.
  - `SYRUP/cases/subsurface_validation/jorn_defaults.json` and
    `SYRUP/docs/subsurface_hydrology/jorn_defaults.md` define the later
    user-selected JORN default: edges 0/0.1/0.2/0.3 m, field capacity 0.10 in
    each layer, evaporation stress 0.30255, E = 1 and retained fitted
    d = 0.0010239461376024856, with its accepted SR33 1x/harmonic
    conductivities. This is a documented user selection, not a new joint fit
    or a MOAB default; preserve that status rather than calling every value
    calibrated.
  - `SYRUP/docs/subsurface_hydrology/jorn_dry_stress/report.md` and its
    `data/case_MOAB2_C_s1.json` retain MOAB's own SR33-derived properties and
    the rounded historical stress 0.2017. Do not replace these with JORN's
    uniform field capacity or stress multiplier, or copy the independent
    algebra-check file as a substitute for the owning source configuration.
  - The GUI adapter must preserve the owning diffusion mode and required
    conductivity inputs. A fitted dimensionless d is not a constant
    diffusivity in m2/s. Initial moisture, storm settings and zero-transpiration
    experimental conditions are not silently promoted to general calibrated
    defaults for growing-plant runs.
- [x] **Integrate committed native planar-base detrending support when
  qualified.** The user directs MAPLE to support the sloping planar hard-bed
  case with compatible detrending. This supersedes treating a boundary or
  slope change as the only eventual remedy. The existing flat-reference
  residual aerodynamic route preserves the physical world surface, base and
  sediment thickness; it is distinct from physically flattening imported
  terrain. The developer prompt in
  `docs/maple_planar_base_detrending_prompt.md` requests native support and
  validation, including the full rectangular GUI case. Until that native
  change is committed and qualified with MSL, report the actual limitation;
  do not remove the check in the GUI or reinterpret saved source locks.

The GUI revision implements the controls, defaults and documented sources above;
all five starter modes pass native input validation. Existing saved cases are
not migrated. Soil resets and plant-grid matching are explicit draft operations.
The following committed-source update integrates MAPLE's planar admission in
authoring controls and previews; production/GPU/full growing execution remains
separately qualified. No production transport, growth or calibration campaign
was performed by the GUI work.

## Committed MAPLE integration — 2026-12-22

MAPLE `4b90cba` includes the accepted planar-base feature `63220c7`. MSL now
passes its resolved slope context into previews, exposes native slope choices
and required settings through controls, and offers an explicit guarded opt-in.
Saved cases are not changed automatically. Native admission metadata, padding
conflicts and negative-cover diagnostics remain visible with links to controls.
See [the compatibility record](msl_maple_sync_20261222.md) for actual source
identities, MASY/SYRUP checks, checkpoint scope and remaining execution limits.

## SYRUP main source integration — 2026-12-24

The reconciled SYRUP main `35c3da1` / `c3dd07dd` has stricter current file-case
admission than the separately qualified `0f27791` / `7c3a2d6c` source discussed
above. MAPLE terrain authoring and wind previews remain available. Water case
setup now reports the actual upstream imported-elevation, bare-initialization
and fixed-base route refusals separately, including simultaneous imported-terrain
and periodic-ramp blockers. MSL preserves authored inputs and shows
“Inputs valid · water setup blocked” when appropriate; no preview or valid-input
badge grants coupled runtime qualification. The original checkpoint source
contract remains strict and a separately named fresh CPU contract binds the
reconciled source. See [the source-pair scope](msl_syrup_sync_20261224.md).
