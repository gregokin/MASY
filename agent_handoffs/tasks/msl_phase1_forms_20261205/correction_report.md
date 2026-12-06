# Claude correction report — MSL Phase 1 forms (source01 review)

Baseline: MASY 0806dab candidate plus archived implementation02. Nothing was executed (no Bash,
tests, browser, network or agents). Root must run the tests and the Edge checks. The source
assertions in the tests do not show how the browser behaves.

## Changed files
- `src/masy/gui/native_child.py`: added metadata constants and shapes, the `default_unavailable` report, and the preview `seed`.
- `src/masy/gui/documents.py`: edit path cap of 35, and remove under an absent parent is a no-op.
- `src/masy/gui/store.py`: `read_snapshot`, `row_integrity`, a tolerant `list_revisions`, and `head_revision`.
- `src/masy/gui/service.py`: consistent `revision()` read, `variant_name` truncation, and `parent.lineage`.
- `src/masy/gui/static/app.js`: the form corrections listed below.
- `src/masy/gui/static/app.css`: pager, breadcrumb and list-item layout.
- `tests/test_gui_forms.py`: new and updated tests.
- `docs/gui_interaction_design.md`, `docs/gui_phase1.md`: status and API text.
- `claude_progress.md`, `claude_correction_report.md`.

`index.html` is unchanged; no new static files or dependencies were added.

## Findings and what changed
- **F1 — fixed.** `transformLocations` and `transformParam` show the effective value of each parameter, taking flat step keys and then `parameters` keys (`parameters` wins, as in native).
  - An edit is written where the effective value lives. A new value follows the step's own form.
  - "Use native default", or clearing the field, removes both locations in one atomic batch, each with an `expect` guard.
  - A shadowed flat value is shown explicitly. Unknown flat and nested keys, and a `parameters` value that is not a mapping, are shown and editable.
  - An invalid enum value is shown as "(not a native choice)".
  - New steps are inserted in the native flat form `{name}`.
  - Backend: removing under an absent mapping parent is now a no-op; contradictory paths are still refused.
  - Integer hints come from the `_need_int` keys and are filtered against the live schema.
- **F2 — fixed.**
  - `listEditor` replaces the numeric-only `scalarList`. Each item keeps its own type (number, string, boolean select, null, or nested list/group). It supports add, delete and up/down reorder with guards.
  - Appends use an explicit type choice. The default comes from the native item type (for example `tuple[str, ...]` → text) or from a homogeneous list. Values are never coerced.
  - Unset native list or dict fields offer "Create empty list" / "Create group". Unset fields whose type is unmapped, and null values, get an explicit typed entry row.
  - Table cells follow the same rules.
- **F3 / F7 — fixed.**
  - `boolSelect` is a three-state select: not set (native default X or "unavailable") / true / false. It is used for schema booleans (`has_header`, topographic-wind `enabled`, `high_wavenumber_filter` and `cache_normalized_modifier`), SYRUP `gravity_drainage`, table cells and generic values. A value that isn't true/false is kept and shown as such.
  - `addFieldRow` and the typed inputs accept only true/false.
  - `parseStrictNumber` (the decimal regex) is used by every numeric input.
- **F4 — fixed.**
  - Metadata `shape` is layer, interface or scalar, transcribed from the SYRUP docstring and functions and checked against the signature.
  - Per-layer conversion is offered only for layer parameters (length L). Interface parameters get L−1, and none is offered when L ≤ 1. Scalar parameters get no conversion; a list there is flagged.
  - Length mismatches are flagged, never altered.
  - Collapsing a list asks for confirmation, listing the differing values that will be dropped, and `remember()` keeps the full list restorable.
  - A note gives the native diffusion-mode rule and flags conflicting fields; nothing is removed.
  - Water defaults come only from the native signature.
- **F5 — fixed.**
  - New choices from native constants: `SURFACE_EDGE_POLICIES`, `_UNIT_TABLES` keys for `value_kind`, and SYRUP `DIFFUSION_MODES` / `BOTTOM_DRAINAGE_MODES`.
  - `GeometrySpec` schema added so the native default is shown.
  - The surface edge policy select is shown even when unset.
  - `value_units` is a select filtered by the effective `value_kind`, with the unit lists from `_UNIT_TABLES`. An incompatible value is kept and flagged, never cleared.
  - Metadata failures show a Retry button and never fall back to a stale schema.
  - Assumption: I used the private `_UNIT_TABLES` because it is the native validator's own kind → table map.
- **F6 — fixed.**
  - Generic lists, tables (including nested-row settings), groups, `otherKeys`, class maps and stratigraphy class maps all paginate at 25 per page, with Previous/Next and go-to-index, so every row is reachable.
  - Table columns are the schema fields plus the keys on the current page.
  - Pending values on other pages are kept and counted.
  - Groups deeper than 4 levels open in a drill-down view with breadcrumb and return, so the rendered DOM stays bounded.
  - The server edit-path cap is raised to 35, matching the `plain()` depth limit.
  - No field requires YAML.
- **F8.1 — fixed.**
  - `list_revisions` checks only that the case row exists, and reads head, total and rows in one read transaction.
  - Each row reports its own verified integrity: `ok`, `digest_mismatch`, `asset_missing` or `unreadable`. A row is never assumed good.
  - Exact loads (`revision()`, `variant`) still verify integrity; `revision()` no longer needs an intact head.
  - In the UI, damaged rows are labelled and cannot be loaded, and opening a damaged case shows its version list.
- **F8.2 — fixed.** The source revision's `parent`, `parent_calibration_id`, `parent_parameter_set_id` and `previous_calibration_application` are copied under `parent.lineage`. The original revision is unchanged.
- **F8.3 — fixed.** The default variant name is truncated so the whole name stays within 160 characters.
- **F8.4 — fixed.** Covered by the single read transaction above.
- **F9 — fixed.**
  - The preview response now includes the native resolver's `seed`. If it is absent, the client parses exactly the submitted files; otherwise it shows "unknown".
  - The prior success is stored as a frozen copy, and failures remain marked.
  - The transform enum value is shown honestly (see F1), and metadata can be retried (see F5).
- **Item 9 — fixed.** A `default_factory` that raises now gives `default_unavailable` (with the reason), not `default: None`, and the UI shows "native default unavailable".

## Tests added or updated (`tests/test_gui_forms.py`)
- **Malformed paths:** remove on a non-container or out-of-range index, and a 36-level path, are refused.
- **Absent parents:** remove under an absent parent is a no-op.
- **Deep paths:** a 35-level path can be set.
- **Transform steps:** a flat step keeps its flat edit. Removing both locations is atomic, and a stale guard rolls back the whole batch.
- **Typed lists:** `columns` is created as `[]`; string append and reorder keep strings; booleans and mixed nested coordinates keep their types.
- **Source checks:** no 20/50/200 truncation, and no "true" coercion.
- **History:**
  - a missing head asset → history still listed, head `asset_missing`, rev 1 `ok`, exact load of rev 1 works, the damaged head is refused, and a variant can be made from rev 1;
  - a tampered digest is reported as `digest_mismatch`.
- **Variants:** a 160-character name gets a truncated default name; `parent.lineage.parent_parameter_set_id` is copied, and the source revision is unchanged.
- **Native metadata (skips if snapshots are unavailable):**
  - `SURFACE_EDGE_POLICIES`, `_UNIT_TABLES`, the geometry default and `has_header` default true, and `columns` typed as a tuple;
  - integer hints are a subset of each step's keys;
  - native flat crop resolves and validates;
  - SYRUP choices and shapes match native, `gravity_drainage` defaults to true, and native accepts L−1 and refuses a wrong length or a list for a scalar.
- **Dataclass defaults:** a failing factory reports `default_unavailable`.
- **Preview:** the `seed` equals the submitted seed.

## Remaining limitations (honest)
- LEAF catalogue and population, unadapted `model.yaml` sections and masks have no schema adapter. They use generic typed controls and remain explicit gaps.
- The SYRUP shape table and the transform integer hints are a transcribed adapter, checked only against parameter names. Native validation stays authoritative.
- Preview comparison is still a numeric summary plus a map toggle, not a difference map.
- I did not run the drill-down, pagination or three-state controls in a browser; Root's Edge checks are required.
- Recoverable values are kept only for the page session (at most 20) plus earlier saved versions.
- Same-case publication from an older version is still variant-only.
- I did not claim universal Phase 1 completion.
- Unused legacy `jsonField` remains in `app.js` (dead code); I removed `summaryTable`.

Not committed.
