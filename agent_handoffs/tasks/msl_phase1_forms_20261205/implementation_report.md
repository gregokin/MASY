# Claude implementation report — MSL Phase 1 form controls (2026-12-05)

Baseline: scoped candidate copied from MASY `0806dab` (hashes in
`.task_context/baseline.json`). Tools used: Read/Write/Edit/Glob/Grep only.
**Nothing was executed**: no tests, no browser, no native call. All behaviour
below is as written, unverified until Root runs the tests and the Edge checks.

## Changed files

- `src/masy/gui/native_child.py` — new `metadata` operation (runs before any
  case staging). `CHOICE_SOURCES` / `SCHEMA_SOURCES` map authoring fields to
  native definitions. Values are read from the committed snapshot each call:
  `BoundaryKind`, `_VALID_TOPOGRAPHY_BASES`, `_TOPOGRAPHY_BASE_SECTION_NAMES`,
  `_VALID_VEGETATION_SOURCES`, import `VALID_IMPORT_FORMATS` /
  `VALID_ROW_ORDERS` / `LENGTH_UNIT_FACTORS` / `VALID_EMPIRICAL_LABELS`,
  `aeolian_process_mode._VALID_MODES`, `detachment_source._VALID_MODES`, and the
  topographic-wind model/filter/spectral/`_VALID_UPDATE_POLICY_MODES`.
  Dataclass field descriptions (name/type/required/default/dimension, nested up
  to depth 3, capped at 400 fields) come from `GrainClass`, `TopographySpec`,
  `RandomPerturbationSpec`, `SurfaceComponentSpec`, `GrainMixtureSpec`,
  `StratigraphicLayerSpec`, `PlantSpec`, `ImportedFieldSpec`,
  `ImportedSourceSpec`, `EmpiricalDomainSpec` and `TopographicWindSpec`.
  Per-base parameter sections are resolved from the `TopographySpec` annotations.
  The transform registry comes from `TRANSFORM_PARAMETER_SCHEMA` and
  `_TRANSFORM_ENUMS`, excluding `AUTOMATIC_TRANSFORMS`. The SYRUP field list
  comes from `inspect.signature(maple_syrup.subsurface.soil_layers)`. Any
  definition that cannot be read is returned as a gap with its reason. LEAF and
  other `model.yaml` sections are always listed as gaps.
- `src/masy/gui/native.py` — unchanged. Metadata reuses `Native.call`, so it
  keeps snapshot isolation, rlimits, the timeout and the before/after source
  identity checks.
- `src/masy/gui/service.py`
  - `metadata()` (`GET /api/metadata`): tries MAPLE+SYRUP first. If SYRUP is
    unavailable it uses MAPLE only and records an explicit SYRUP gap. On any
    failure it returns `available:false` with the reason and no fallback schema.
  - `revision()` returns an exact saved revision. `variant()` creates a new case
    with `parent = {case_id, revision, revision_id, relation}` and carries over
    the calibration/parameter-set bindings and `calibration_application`
    (allowed because the inputs are byte-identical).
  - Routes: `GET revisions/page/<n>`, `GET revisions/<n>`,
    `POST revisions/<n>/variant`. Query strings are still refused.
- `src/masy/gui/store.py` — `list_revisions(case_id, page)` returns 20 rows per
  page, newest first, metadata only (no documents).
- `src/masy/gui/documents.py` — `render_edits` now goes through
  `_edit_checked` / `apply_edit`:
  - `set`: the legacy `{file,path,value}` form, unchanged.
  - `remove`: deletes a dict key or list item; removing an absent key is an
    idempotent "use native default"; a missing parent is an error.
  - `insert`: list index only; creates a missing list only at index 0.
  - `move`
  - An optional `expect` guard returns 409 `edit_stale`.
  - Batches stay atomic. Strict key sets reject malformed edits.
- `src/masy/gui/static/app.js` — control library:
  - Controls: `selectField`, `boundaryField`, `objectForm` / `schemaField`,
    `valueEditor` (generic recursive editor, depth ≤ 6), `addFieldRow`,
    `listTable` (editable rows with ↑/↓/Delete), `scalarList`, `classMap`,
    `basePicker` / `baseParams`, `importElevationForm`, `transformsEditor`,
    `updatePolicyForm`, `soilLayersForm`.
  - Panels: the grid, terrain, sediment, soil, plants/LEAF and wind panels use
    these controls instead of JSON blocks. The JSON-block helper remains but is
    unused.
  - YAML tab: read-only by default; editing needs the explicit advanced toggle.
  - Preview: keeps one prior successful preview and a failure state (the last
    success is never relabelled), with a compare table (seed and min/max/mean),
    a prior/latest map toggle and collapsible provenance.
  - New random realization: sets a visible `crypto.getRandomValues` seed through
    a guarded `set`.
  - Versions dialog: paginated list; Inspect is read-only; Open latest; Open as
    new variant.
  - Recently-removed panel: restores values removed by explicit method or
    boundary changes.
  - Metadata is loaded once after bootstrap.
- `src/masy/gui/static/index.html` — adds a `Versions…` toolbar button.
- `src/masy/gui/static/app.css` — small styles for the new controls.
- `tests/test_gui_forms.py` (new) — tests for:
  - structured ops (legacy set, remove, boundary periodic, list
    insert/move/delete, stale guard, atomic failure, malformed paths)
  - static no-dynamic-HTML check
  - pagination, exact load, variant lineage and old-base conflict
  - manual binding carried by a variant, then invalidated on edit
  - explicit metadata unavailability
  - native choices equal the owning definitions (imported from the actual
    snapshot path)
  - native terrain: hill vs flat, same-seed repeat, new seed differs and is
    saved.
  Native tests **skip** when the snapshot or preview is unavailable. Root
  should treat a skip as not verified.
- `docs/gui_interaction_design.md`, `docs/gui_phase1.md` — status and API.

## Design choices

- New controls live in `app.js`; no new static file, so the server allowlist is
  unchanged.
- Method changes (topography base, additional-component base) remove every
  other native base section and add an empty section for the new base, so the
  draft has exactly one matching section. Required fields then show as
  "required · missing". Removed sections are kept as restorable values on the
  page and in earlier saved versions.
- Boundary → prescribed converts to the mapping form `{kind: prescribed}` and
  shows a flux field for each grain class.
- Boundary → periodic asks for confirmation, then removes
  `inflow_flux_kg_m_s` with an `expect` guard and sets `kind`. Unrelated
  mapping keys are preserved.
- New table rows are inserted as `{}`. No values are invented, class IDs are
  never renamed, and add/delete/reorder is refused while any field in that list
  still has an unapplied value.
- The SYRUP scalar ↔ per-layer toggle only repeats or selects a value the user
  already entered.
- Reduced-wind C/u*it keep the existing manual/calibration workflow. There is
  still no u*ft input.
- The update-policy form shows cadence/threshold fields only when the mode needs
  them. It labels `elevation_threshold` as "Δ elevation since last recompute"
  and says explicitly that the terrain preview does not evaluate this
  runtime-only policy.

## Remaining gaps (honest)

- Nothing was run.
  - JS syntax and runtime behaviour are unverified.
  - The `get_type_hints` resolution on native dataclasses is unverified. A
    failure there degrades to string types and generic controls.
- "Required" in field descriptions is a constructor-level requirement. Native
  cross-field rules (for example, the mandatory perturbation, or
  `correlation_length` either/or) are reported only by native validation.
- LEAF species/population: generic controls only, no schema adapter.
- Other `model.yaml` sections: generic controls, no choice metadata.
- Masks and surface edge policy have no dedicated widgets; they are reached
  through generic geometry/advanced controls.
- Sediment/vegetation imports other than elevation use generic controls.
- Import `value_units` choices are shown as text, not a select.
- Preview comparison is a summary table plus a map toggle, not a difference
  map.
- Old versions can be opened only as a new variant. Same-case publication from
  an old base is refused by the existing conflict check.
- Phase 2 schedule editing and library are not touched. Navigation still marks
  later phases as "later".
- Phase 1 is **not** claimed universally complete.
