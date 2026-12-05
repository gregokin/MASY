# MSL interaction design

User direction, 2026-12-05: MSL edits native model inputs through ordinary GUI
controls. Users can optionally inspect the corresponding YAML. They can inspect
results, adjust settings and regenerate where supported, and browse and reload
their previous work. This requirement applies across all five GUI phases and
model modes. It strengthens the existing Phase 1 foundation; the gaps below are
implementation work, not features already delivered by this design document.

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

| Area | Current foundation | Required work under this design |
| --- | --- | --- |
| Simple fields | Individual geometry and other scalar controls exist | Cover all supported settings, optional values and conditional fields |
| Choices and nested inputs | Most use JSON blocks: boundaries, native wind model selection, sediment classes/mixtures, soil/water and plants/LEAF | Native choice selectors and associated individual fields/tables |
| Inputs reached through the native editor | Stratigraphy, masks, some water settings and removal of optional keys still need direct document edits | Controls covering these supported inputs and explicit clear/default actions |
| Terrain | Bounded native terrain preview and stale-result indicator exist; terrain editing is partly block-based | Native method/parameter controls, regenerate/compare, visible result provenance and saved generation recipes |
| YAML | Native document editor/view exists | Optional synchronized inspection; no required raw editing in a supported workflow |
| Cases | Named library opens/duplicates latest cases; immutable revisions are stored, but earlier-revision API/UI access is absent | Prior-version API and browser, loading/comparison, and explicit edit-parent lineage with head conflict checks |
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
