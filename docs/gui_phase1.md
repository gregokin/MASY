# MSL Phase 1: Case Designer

The Case Designer is a browser application backed by a local Python worker.
It authors reusable input packages for MAPLE, SYRUP, MAPLE–SYRUP,
SYRUP–LEAF and MAPLE–SYRUP–LEAF. It does not launch wind, water, plant
growth or calibration campaigns. Later workspaces are shown as future phases.

## Start and connect

Use the existing MAPLE environment. Nothing is installed:

```bash
/home/okin/MAPLE/.venv/bin/python -I -B /home/okin/MASY/tools/msl_gui.py \
  --data-dir /home/okin/MASY/projects/msl-library \
  --import-root /home/okin/MAPLE/cases \
  --port 8765
```

The worker prints its URL and library directory. Open
`http://127.0.0.1:8765/` on that machine. To use a Mac or Windows laptop,
start the worker on the Linux execution machine, then run on the laptop:

```bash
ssh -N -L 8765:127.0.0.1:8765 USER@REMOTE_HOST
```

Replace USER and REMOTE_HOST with the real SSH login. Open
`http://127.0.0.1:8765/` on the laptop. **Use the same port on both ends.**
If 8765 is occupied, choose another port for both the worker and tunnel.
The worker accepts only loopback Host/Origin values and API writes require
a session token; it is not configured as a public website.
This Phase 1 service assumes a trusted single-user machine or account context:
the token prevents cross-site browser writes, but is not authentication against
other local OS users. Use an isolated private worker for sensitive inputs on a
shared host; multiuser service authentication belongs to the operational worker
deployment in Phase 3.

Closing the browser preserves saved cases. The foreground worker stops with
Ctrl+C and can reopen the same library. There are no simulation jobs to keep
alive in this phase. This implementation is checked on this Linux/WSL worker;
Windows PCs can use a Linux/WSL worker, while native Windows worker packaging
and general platform qualification remain separate work. A Mac is a remote
browser client in the requested scope.

## Case workflow

The [MSL interaction design](gui_interaction_design.md) is the governing
cross-phase requirement: supported workflows use dropdowns, individual fields
and editable tables, with optional YAML inspection, repeatable native previews
and saved-work browsing/loading. The current implementation below is an initial
foundation. Its remaining JSON block editors and incomplete control coverage
are explicit Phase 1 gaps; stored revision history still needs user-facing
prior-version browsing. The schedule editor/library remains Phase 2 work.

Create a case or import a native case directory. New cases contain a labelled,
illustrative MAPLE landscape and wind example; they are not a calibrated
scientific recommendation. Soil and biological response parameters start
incomplete, so users supply the native inputs rather than inherit invented laws.

The inspector provides geometry, boundaries, topography, sediment, soil/water,
plants, wind-parameter sources, native documents and provenance/assets. Simple
fields and structured JSON editors write through the same native YAML documents.
Advanced fields are retained. A structured edit re-renders its document and may
remove comments there; unedited documents retain their exact UTF-8 bytes.
JSON fields have an explicit Apply action. Finish/apply field edits before saving.

Mode changes preserve every authored document and revalidate the draft. The
bare MAPLE–SYRUP mode refuses plant content instead of deleting it. The two
growing modes use the same engine design; SYRUP–LEAF is the zero-wind schedule
case, not a separate restart/scheduler implementation.

The library stores immutable revisions, content-addressed source assets, exact
authored bytes and parent identities. Concurrent edits to the same revision
return a conflict and keep the browser draft. Duplicate creates a separate
case, retaining input lineage and applicable calibration evidence. No case edit
rewrites an earlier revision or run.
If saving a draft as a new case fails after its initial duplicate is created,
that named copy remains in the library for recovery; the original is unchanged.

Imports from a worker-side path are restricted to explicitly configured
`--import-root` directories. Browser uploads distinguish authored YAML from
`source/` inputs. Generated processed/output/diagnostic directories are not
imported. Uploading an asset does not silently declare its units, orientation or
native role; author that reference explicitly. Invalid UTF-8, duplicate YAML
keys, aliases and unsafe paths are refused with a reason. Exports contain exact
saved input bytes, assets and `msl_case.json`; they are authored cases, not
compiled beds or physical checkpoints. To reimport a ZIP, extract it and select
the package directory.

## Native checks and previews

Validation uses MAPLE's public `resolve_case_package`, SYRUP's native
`soil_layers` constructor and initial-moisture validation, and LEAF's catalog
and population-generation configuration validators. The water authoring adapter
currently supports the `layered_subsurface` profile. Other native water profiles
remain explicit adapter gaps; their saved inputs are preserved. The initial
water check uses one native CPU cell to check layer moisture, not a hydraulic
event. Growing modes also check latitude, matching root-layer counts and the
shared MAPLE/LEAF geometry, origin and periodicity.

The extra `water.yaml` and `leaf.yaml` documents are MSL authoring containers
for named native constructor inputs. Their acceptance does not mean a new
standalone combined case CLI, population handoff or run profile is qualified.
Scheduling, physical runtime preparation and execution remain later phases.

Each native check selects current clean committed package sources, makes an
immutable source snapshot, verifies hashes and import origins, and detects
source drift before accepting a receipt. Dirty runtime sources refuse the
check. These are **authoring-validator snapshots**, not qualified transport
runtime bundles, and never rebind old locks/checkpoints. No upstream source or
existing model environment is modified.

Terrain previews call MAPLE's real generator/import-transform path without
compiling a voxel bed or advancing a model. They are bounded by grid cells,
memory, time and response size. Display samples and row-0-south coordinates are
labelled. Explicit prescribed plant objects are overlaid with native clockwise
orientation from north; other plant representations remain in their native
inputs and are not replaced by an invented overlay. Soil-depth cross sections
show the validated layer edges when available.

## Calibration and manual parameters

Register an existing JSON report by upload or an allowed worker-side path.
The report's exact bytes define its immutable result identity, independently
of its family label. Identical report bytes reuse one registry record; matching
labels alone never merge different reports. Native report checks are stored as
separate observations, so re-registering after a source change can refresh the
technical status without rewriting the original report.

Supported reports use MAPLE's actual reader and application dry-run. Preview
shows native changes; Apply is bound to the exact case revision, report,
candidate and source identity. Publication happens in a staged case and creates
a new saved revision. Only this path can establish a calibration binding.
Editing applied inputs removes that current binding and retains its historical
parent evidence. Duplicating unchanged inputs carries the application receipt.

Older/unusable reports remain visible with their actual native refusal reason
and unknown provenance; registering them never triggers a calibration campaign.
Already calibrated cases can be imported through their existing native authored
block. Native case validation is disclosed separately from full report-application
validation. Campaign request fingerprints and bound artifact manifests remain
unknown unless actually provided; Phase 2 implements campaign scheduling.

Manual sets contain user-prescribed C (dimensionless) and u*it (m/s), entered
text and resolved native numeric values, source identity and optional historical
parent report. No fitted envelope, uncertainty or measured acceptance is invented.
Attachment writes only the reduced parameter block and leaves native wind-model
selection unchanged. Choose reduced physics separately in the native model
selection inputs. Windless modes refuse manual wind attachment.

MAPLE `38eb2f7` now accepts the native `parameter_source: manual` schema.
MSL detects it through the native resolver; the existing Phase 1 fields need
no redesign. A reduced case with prescribed C and u*it can pass native authoring
validation and reports `calibration_applicability: not_assessed_user_prescribed`.
Older configured source trees still show their actual native refusal. The
original Phase 1 qualification remains bound to its original source revision;
the new source has a separate integration receipt. Authoring validation does
not qualify a transport runtime or a restart migration. MSL never disguises
manual values as calibration evidence. The reduced editor preserves impact-only
behavior and has no unused u*ft input. The separate initiation/continuation science task is
unchanged. Persistent-water wind profiles disclose their temporary dry-wind
approximation and missing moisture suppression without resetting actual water.

## API and budgets

The API uses `/api/bootstrap`, `/api/cases`, revisioned case GET/PUT/duplicate,
import/export, native validate/preview, document parse/render, source uploads,
manual sets and native calibration preview/application. Case IDs are stable
UUIDs; revision and input hashes identify saved contents. Future jobs will bind
those identities rather than mutable browser state.

The shared identifier contract reserves 32-lowercase-hex UUIDs for future
`job_id` and `attempt_id`, with each attempt binding `case_id`, immutable
`revision_id`, its parent attempt where applicable, and the qualified runtime
lock. They are distinct from calibration family labels, report hashes and
manual-set hashes. Phase 1 creates no job/attempt records or execution endpoint.

Service limits lists the worker's effective authoring budgets. `--help` exposes
byte, asset, preview-cell/sample, native-memory, native-timeout, snapshot and
native-response allowances. These are case-authoring service controls, separate
from simulation numerical settings and Phase 3 execution/restart budgets. No
historical simulation cap is silently made a scientific restriction. Oversized
previews/imports refuse before applying a case change. No automatic recalibration,
retry loop, GPU selection or backend fallback occurs.

Concurrent request count, socket deadline and a free-disk staging reserve are
also configurable and visible. Native checks serialize, and authoring budgets
are admission/enforcement scopes as described; they are not a claim of measured
whole-process RSS or a substitute for Phase 3 simulation resource accounting.

Verification receipts and independent review dispositions are retained in
`agent_handoffs/tasks/msl_gui_phase1_20261204/` on the development machine.
