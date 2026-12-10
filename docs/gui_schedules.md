# MSL GUI schedule library (data only)

Status: independently reviewed authoring implementation in
`src/masy/gui/schedules.py`, with HTTP routes, normal Scheduler controls and
verified fixture/native/API/browser checks. Source and test receipts are in
`agent_handoffs/tasks/msl_gui_punchlist_20261207/`. Schedule attachment is saved
authoring metadata; it does not launch a model or qualify execution/restart.

## Meaning

A saved schedule is an ordered `masy.dense_schedule.v1` list of `wind` and
`rain` events. Scientific checks, the normalized record and the digest come
from the existing validator, `masy.dense_schedule.DenseSchedule.from_input`
/ `as_record` / `as_input` / `digest`. No event, time or forcing logic is
copied into the GUI module, and no native model is imported.

What this does **not** cover:

- Fixed-calendar, nominal-daily, interevent, evapotranspiration or growth
  scheduling. Absolute/calendar/native time keys are refused, including in
  drafts. A growing-plant mode bound to such a schedule gets an explicit note
  that no interevent/growth periods are scheduled.
- Timeline end prediction. `recession_guard_s` is a finite guard after
  rainfall ends, not a planned event duration. When native water completion
  and wind settlement happen is unknown until a native run finishes them.
- Execution. Bindings always carry `execution_ready: false`. No source is
  rebound, no run is prepared, and native case documents (for example
  `wind.yaml` blocks) are not replaced or synchronized.

## Drafts and budgets

A draft must have the right structure: `{schema, events}`, with each event
having a known `kind`, only that kind's fields, and for rain, interval rows with
`duration_s`/`intensity_mm_h` only. Physical fields may be missing or `null`
(not yet entered). Values must be plain finite numbers. Strings, booleans and
nested values are refused. No default forcing value is ever filled in. Each
saved revision stores the actual validator outcome (`valid`, its first
finding, the digest when valid). Because the validator stops at its first
error, a draft may still have more problems after the reported one is fixed.

Budgets are GUI engineering limits, not science:
`max_schedule_events` (default 1000) and `max_schedule_intervals` (default
10000 across all rain events). Both are read from the service limits when
present. The document must also fit `max_document_bytes`/`max_request_bytes`,
and the disk reserve is checked before writing.

## Storage and versions

The existing `records` table holds:

- `schedule_revision`, id `<schedule_id>/<revision:010d>`: immutable payload
  with `schema`, `schedule_id`, `revision`, `name`, `document`, `validation`,
  `parent` (the version the edits came from), `previous_head`, `provenance`,
  `created_at` and `revision_id` (SHA-256 of the canonical payload without
  itself).
- `schedule_head`, id `<schedule_id>`: the current revision pointer.

`save` and `import_events` require the exact current `base_revision`. Checking
the head, appending the revision and moving the head all happen in one SQLite
`BEGIN IMMEDIATE` transaction, so a stale writer gets 409 even when it runs in a
separate process. Saving unchanged content creates no revision. An optional
`loaded_revision` records an older loaded version as the parent of the edits.
The head guard still applies.

Every read checks the revision digest, and a damaged revision is refused with
409. `list_revisions` (20 per page, newest first) still lists the other
versions, each with its own integrity.

## API (Python; routes to be wired separately)

| Function | Purpose |
| --- | --- |
| `list_schedules(store)` | Latest summary per schedule id (damaged heads listed with integrity) |
| `create(service, {name, schedule?})` | New random 32-hex id, revision 1 |
| `get(store, id, revision=None)` | Exact verified revision |
| `list_revisions(store, id, page=0)` | Bounded metadata |
| `save(service, id, {base_revision, name?, schedule?, loaded_revision?})` | New revision |
| `import_events(service, id, {base_revision, donor_schedule_id, donor_revision, indices, strategy, insert_index?})` | Selected donor events in the given order; `replace`/`append`/`insert`. The receipt records donor and parent identities |
| `preview(service, {schedule, mode?})` | No write; the validator digest/record when valid, plus mode findings |
| `attach(service, case_id, {base_revision, schedule_id, schedule_revision})` | New case revision with `schedule_binding`. Requires a currently valid schedule and wind/rain kinds the case mode supports |
| `binding_status(store, case)` | Read-only recheck, for example after a mode edit |
| `copy_bound_schedule(source, dest, binding)` | Used by `library.copy_case` |
| `import_case_schedule(store, target, donor, data)` | Used by `components.preview` |

IDs must be 32 lowercase hex strings, and revisions must be positive `int`s. A
`bool` is refused for both.

### Binding

`schedule_binding` contains `schema` (`msl.schedule-binding.v1`),
`schedule_id`, `schedule_revision`, `revision_id`, `schedule_sha256`
(the actual validator digest), `schedule_schema`, `name`, `event_kinds`,
`event_count`, `mode`, `provenance`, `execution_ready: false` and `notes`.
`resolve_binding` reloads the exact revision, checks its digest, re-runs the
validator and requires both identities to match.

### Case component import

`import_case_schedule` requires the donor case revision to carry a
`schedule_binding`. Optional `schedule_indices` selects events (default all).
`schedule_strategy` is `replace`, `append` or `insert`, with
`schedule_insert_index` for `insert`. `append`/`insert` merge into the target's
currently bound schedule. Validity and mode compatibility are checked before
anything is stored. A full unchanged import binds the donor's exact revision. A
subset or merge stores an immutable derived schedule whose id is computed from
the receipt and document, so an identical preview reuses it. No case and no
existing schedule head changes during preview. `components.apply` then saves
the binding on the target case. No replay, transport or calibration meaning is
implied.

### Library copy

`copy_bound_schedule` publishes the exact referenced document as revision 1 of
a destination schedule whose id is computed from the source identity. It is
reused on repeated copies. Its provenance records the source library, schedule
id, revision, `revision_id`, digest, parent and the source provenance (one
level deep). If the destination already resolves the same identity, the binding
is returned unchanged. Cases are not changed by this helper.

## Known gaps

- Case `duplicate` and `variant` (service.py) do not carry `schedule_binding`.
- A case mode edit through the ordinary save path does not revalidate a binding.
  `binding_status` reports the problem but nothing calls it yet.
- There is no detach operation.
- Routes, frontend table/timeline controls and library-scope header checks for
  these endpoints are not wired.
- The derived/copied schedules from previews show up in `list_schedules`
  (`origin` = `case_import` / `library_copy`), including previews that were
  never applied.
