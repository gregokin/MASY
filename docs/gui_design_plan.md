# MSL GUI design phases

MSL is the name of the MAPLE–SYRUP–LEAF GUI. It will provide case design,
scheduling, calibration management, execution, monitoring and results for five
model modes. This is the cross-phase design target. Case design, schedule authoring and the calibration review workflow are implemented; later execution/results work remains.
Development follows the five phases below. These are GUI phases, separate from
the existing MAPLE, SYRUP, LEAF and MASY phase numbers.
The workspaces accumulate as phases are delivered; users can return to them
without following a wizard every time.

## Model modes

| Mode | Transport | Vegetation | Coupled subsurface hydrology |
| --- | --- | --- | --- |
| MAPLE | Wind | Plants present; growth disabled | No SYRUP–LEAF water/growth coupling |
| SYRUP | Water | Plants present; growth disabled | Native SYRUP options depend on the selected profile |
| MAPLE–SYRUP | Sequential wind and water | No plants | Native SYRUP options depend on the selected profile |
| SYRUP–LEAF | Water | Growing plants | Required |
| MAPLE–SYRUP–LEAF | Sequential wind and water | Growing plants | Required |

Growth disabled does not define a new burial, damage or mortality law. The GUI
must use the selected native vegetation treatment. It must not infer a new
physical model from a mode name. All five modes belong in the design from the
start; execution is enabled only for a compatible, qualified native profile.

The growing-plant modes share one coordinating engine and one combined
checkpoint system. SYRUP–LEAF is an MSL run whose schedule contains no wind
events. It does not need a separate scheduler or restart implementation.
Qualify the shared engine with both zero-wind and wind-bearing schedules;
unused wind continuation state may be absent, explicitly represented in the
checkpoint. The original schedule remains locked during ordinary restart.

## Deployment and execution

The same browser interface will support two arrangements:

| Arrangement | Interface | Execution and authoritative files |
| --- | --- | --- |
| Local PC | Browser on the PC | Worker service on the same PC, using CPU or supported GPUs |
| Remote machine | Browser on a macOS or Windows laptop | Worker service on the remote Linux CPU/GPU machine |

The worker service owns job supervision, input snapshots, checkpoints and
outputs. Closing the browser or losing the laptop connection leaves the remote
job running; reconnecting recovers its durable status. A local computer must
remain powered and awake for a local job to continue. Interface reconnection,
worker recovery and physical model restart are distinct operations.

Each workspace shows the selected execution machine and which files are local
to that machine. Uploading, downloading and opening a server-side case must be
explicit. Large simulation arrays stay with the worker; the interface requests
bounded previews, summaries and selected exports. The initial remote connection
design uses an authenticated private connection, such as an SSH tunnel, without
requiring a public website or cloud storage.

Machines with no GPU remain a required CPU execution target. On machines with
multiple GPUs, expose device availability and explicit job-to-device assignment.
The current integrated CUDA sessions use one selected device per simulation;
running separate jobs on different GPUs and distributing one simulation across
GPUs are separate capabilities. The latter is not currently qualified. Do not
silently change backend or device on launch or restart.

Browser access on Windows/macOS and native local model execution are separate
platform requirements. The required local PC targets are Windows and Linux,
including CPU-only operation. The inspected host already runs a WSL2 Linux
kernel; existing results apply to their exact recorded environments. Supporting
installation on other Windows PCs still needs packaging and qualification;
native Windows and a Linux worker hosted on Windows remain distinct options.
A Mac laptop is a remote client in the requested scope. No UI toolkit or new
model environment is selected here.

## Configurable execution limits

All execution limits chosen for previous experiments must become visible MSL
settings, rather than hidden constants or universal defaults. Users can edit
engineering budgets for the selected run, calibration campaign or rendering job
and save named presets. Historical values belong to labelled presets with their
provenance; this plan selects no new numeric defaults.

| Group | Settings to expose where used by the native or wrapper path |
| --- | --- |
| Time and CPU | Whole-job, per-attempt and per-event wall allowances; cumulative CPU time; startup/compile/render deadlines; CPU/thread allocation; model-elapsed guards with their native meaning |
| Host memory | Native payload/workspace budgets, staging/copy/checkpoint allowances, process RSS and address-space ceilings, and reserved free host memory |
| GPU memory | Selected device, native/device-pool budgets, driver allocation ceilings, temporary workspace and free-device reserves, separately from host memory |
| Wind capacity | Cohort/pool limits, forcing-block limits, wind accounting/step budgets and settlement/finalization guards |
| Water and plant work | Native step and evolve-call guards, recession-occurrence limits, supported plant/root/canopy capacities and transactional workspace bounds |
| Geometry and storage capacity | Admitted cell/class/voxel/window counts, deep-store and journal allowances, batch/scan limits and supported representation constraints |
| Files and persistence | Run/checkpoint/temp disk budgets, free-space reserves, file/member/count/byte ceilings, log limits and checkpoint cadence |
| Diagnostics and media | Snapshot/frame counts, per-frame and history bytes, capture cadence, rendering time/memory/output limits |

Each control shows its units, scope, origin (preset, user, native or host),
requested value and effective value. Distinguish per-call, per-event,
per-attempt and cumulative limits; wall time, CPU time and physical model time
are different quantities. Display whether a limit is actively enforced,
sampled by a guard, or only an admission estimate. Native array budgets do not
by themselves bound process RSS, driver/JIT memory or whole-job disk use.

Preflight must show the resolved policy and actual machine/OS/backend ceilings,
refuse an unsupported request with its reason, and never silently clamp a value.
A historical task cap is not a scientific restriction. When a current wrapper
has a hard-coded cap, replacing it with a validated owning configuration path
is implementation work; a GUI control that the worker ignores is unacceptable.
Genuine representation or native compatibility restrictions remain visible
and explain why a requested value is unavailable until that path is extended
and qualified. Changing a case's grid or storage layout is not simply raising
its admission budget.

Expose existing native timestep, retry and event-completion controls in a
separate numerical/model-settings group. Their values retain their native
units and semantics; they must not be silently altered to escape a resource
failure. Conservation tolerances, forcing duration and quiet/completion criteria
are not interchangeable with time/memory/cohort budgets. A limit stop is always
incomplete work, never a completed wind or water event.

Store the requested and effective policies with every attempt, checkpoint and
result. Show current usage, sampled peaks, remaining allowance where meaningful,
and the sampling/measurement basis. A limit change records old/new values and
its scope; it does not overwrite the original policy or erase consumed CPU,
wall time, failed work or previous attempts.

### Recovery after a limit failure

Required MSL behavior: offer **Restart from last checkpoint** after a time,
memory, cohort or other limit stops a run. Identify the actual limit, configured
and effective bounds, observed usage when available, and the latest fully
published, validated checkpoint in that run's lineage. Show its model time,
event/day cursor, next operation and the work since it that will be repeated.
Restart uses the user's command; it is not an automatic retry loop.

Publish an initial checkpoint before transport and subsequent native safe-point
or accepted-boundary checkpoints according to the selected profile. Keep the
previous accepted publication until its replacement is durable, retaining all
referenced native/deep-store files. Recovery must work after abrupt process
death or OOM; it cannot depend on successfully allocating or writing a final
checkpoint after memory/disk exhaustion. If no valid checkpoint exists, explain
that fact and offer an ordinary new attempt, not a falsely labelled resume.

The restart screen lets users amend supported engineering budgets, such as
wall/CPU allowance or host/device memory, before launching a new attempt from
the saved state. Keep the original checkpoint and bind the new attempt to its
parent digest plus an explicit resource-policy amendment. Preserve model
sources, scientific inputs, calibration identity, physical/nominal clocks,
native inventories, accepted receipts and exactly-once cursors. Earlier
accepted rain, export, uptake and growth must not run twice. An unfinished event
may have to restart at its beginning when only its preceding boundary was saved;
do not represent that as continuation of the failed timestep.

This requires an independently qualified budget-amendment contract. Existing
profiles may hash limits into their exact executor/checkpoint identity; MSL must
not remove those guards or rewrite an old manifest to accept changed budgets.
If increasing a cohort capacity requires native pool resizing or storage
migration, the owning backend must provide and qualify lossless continuation
before it can be advertised. A larger budget also has to satisfy real OS/device
ceilings. Unsupported amendments stay explicit implementation gaps; the required
core recovery flow is not complete merely because a restart button is shown.

Keep consumed/remaining counters according to their declared per-attempt,
per-event or cumulative scope. A fresh process may have new OS CPU counters,
while prior attempt totals remain in the job history; restoring physical clocks
must not reset accounting to obtain a larger allowance. Bound output/log and
checkpoint staging separately so an output quota failure preserves the prior
checkpoint. Completed calibration reuse remains governed by its actual native
inputs and applicability, not invalidated solely by changing a resource budget.
Incomplete calibration/progress evidence never becomes a usable fit on retry.

## Reduced wind calibration management

MSL must find and reuse existing applicable MAPLE reduced-wind calibrations
before scheduling new calibration computation. Calibration is a persistent
library shared by cases and runs, integrated across the five phases below.
The owning offline workflow remains MAPLE's `calibrate-detachment` and
`apply-calibration` APIs. Production runs consume the selected calibration;
they never silently recalibrate.

User clarification, 18 December 2026: present **Use an existing calibration**
and **Run a new calibration for this case** as explicit routes. Existing records
must expose grain sizes in µm, mixture details and the reference/target models
with source versions and status, so users can compare them before selecting.
New campaigns use editable model selectors and grain rows, initially matching
the current case's relevant settings where natively supported, and offer
**Match current case** after overrides. For a reduced-mode case, resolve the
detailed reference model from verified native mappings or recorded provenance;
require a choice when unresolved. A change to calibration settings does not
silently change the case. Check for completed or running matches before an
explicit launch. The [calibration interaction requirements](gui_interaction_design.md#calibration-choice--2026-12-18)
specify these controls and the current native support boundary. Campaign launch
remains planned execution-workspace functionality.

User extension, 21 December 2026: provide **both COMSALT calibration engines**:
**MAPLE native COMSALT** and the **standalone COMSALT program**, selectable for
each campaign. Derive supported calibration inputs from the selected cases and
return measured u*it plus a fitted C with quality/applicability evidence. Each
engine needs its own qualified adapter. Show implementation/version separately
from the target reduced closure, retain each report and flux definition, and
include the engine and version in reuse/deduplication and provenance. Offering
both does not automatically run both; one engine's result is not an exact
request match for the other. Do not silently substitute an engine or the legacy
coupled reference, or transfer unsupported reports as manual values. See
the [COMSALT interaction and support prerequisites](gui_interaction_design.md#comsalt-calibration-option--2026-12-21).
MAPLE's native candidate is currently uncommitted and its report is not accepted
by the current application reader; a standalone adapter has not yet been
verified. The choice of implementations is resolved: both are required. This
is a requested workflow, not a delivered GUI campaign launcher or a
calibration/model dispatch.

Standalone COMSALT is a separately installed external dependency and must never
be included as program source, binaries, archives or copied runtime trees in
MSL Git. With Jasper's complete ZIP extracted externally and its structure
preserved, use two worker-side setup inputs: **MATLAB command** (auto-detect
with override) and **COMSALT main.m** (file selector). Derive the program folder
and provenance automatically, perform required-file/version/runtime checks,
and provide a missing-install route to the
[setup instructions](standalone_comsalt_setup.md). Store engine identities and
hashes in provenance while leaving the program external; track only MSL-owned
adapter code and instructions. Installation is on the machine running the
calibration. A missing/unsupported installation disables that launch action,
with an explanation and a recheck action, while retaining access to saved
calibrations. No automatic installation or calibration follows a setup check.
The standalone MATLAB campaign editor also needs a **Turbulence: On / Off**
control, mapped to the verified setting in the supplied COMSALT distribution.
Keep this with campaign physics rather than the two installation-path fields.
Show/store its effective value with the calibration and include it in request
fingerprints, so on/off campaigns are not exact reuse matches. Missing evidence
in older reports remains unknown. No default or native-MAPLE turbulence support
is inferred from this request.

The library can register existing native reports in explicitly selected local
or remote directories and publish newly completed campaigns. Keep the original
report, per-arm CSV and progress evidence with their hashes and storage
locations. Preserve failed, interrupted, recovered, unusable and superseded
attempts with their actual status; none becomes a completed usable calibration
merely because a report file exists. Imported records with incomplete provenance
remain visible for review rather than silently becoming reusable or triggering
an automatic rerun.

Keep three identities distinct:

| Identity | Purpose |
| --- | --- |
| Native calibration ID | Human-readable configuration/family label; retain it unchanged |
| Calibration request fingerprint | Detect an already completed or running identical campaign before launching duplicate work |
| Result identity | Hash of the immutable specific report and its bound artifact manifest; distinguish repeated campaigns and record exactly what a case used |

MAPLE's native `calibration_id` is not a unique campaign identifier: campaigns
with different wind grids, timesteps or observation windows can share it. A
label match alone must never be treated as a cache hit.

Build the request fingerprint from the complete resolved native calibration
inputs: fixture/preset and case identity, grains and mixture, fluid properties,
hop/impact and response settings, air-speed factor, threshold protocol, wind
grids, timesteps, initialization/history and observation/refinement controls,
seeds where used, and the calibration/physics source identities. Record source
commits, full runtime manifests, report schema, method version, backend/device,
limits and execution environment as provenance. Which changes affect reuse is
an explicit versioned compatibility rule backed by native validation; neither
a whole-repository HEAD nor a matching filename proves applicability.

An exact completed, usable and previously accepted campaign can satisfy the
same request without simulation.
A different completed campaign with a supported report may also be an
applicable calibration for a target case: use MAPLE's report validation and
application dry-run to check that case rather than requiring its entire
terrain, output settings or
schedule to match the calibration fixture. Those target differences alone do
not justify recomputing a calibration. Preserve native source/schema guards and
runtime local-shear/composition envelope checks. Technical compatibility and the
recorded scientific applicability decision remain distinct; MSL must not infer
validity beyond a report's measured envelope or invent a fitting criterion.

Before a calibration launch, show an exact reusable result, a potentially
applicable existing result with the compatibility differences, an already
running matching job, or the reason new work is needed. Reuse a previously
accepted applicable result without repeating its calibration or requiring a
fresh applicability decision for every unchanged case. Job creation must
reserve the request identity durably so reconnects and concurrent local/remote
requests cannot launch the same campaign twice in the coordinated registry.
An explicit repeat creates a new attempt and preserves the earlier result.

Applying a supported report creates a new editable case revision through the
native application path and records the exact report/manifest hashes,
compatibility check, resolved coefficients and validity/uncertainty information.
Every launched run and checkpoint binds that revision and the report or
authored-block identity described below. A later
replacement or invalidation changes library status without rewriting past
cases, runs or checkpoints. Retain the relationships from calibration to case,
run, figure and movie. Transferring a report between machines preserves its
identity and checks its dependencies; a path change alone is not a new campaign.

The current native [reduced-mode guide](../../MAPLE/docs/user-guide/reduced-detachment-mode.md)
describes offline measurement, report identity, compatible reuse, application
checks and the fact that production never refits. The registry, deduplication
and GUI workflow above are MSL requirements, not existing implemented services.

### Existing calibrated cases and older reports

The inspected native application tool accepts only completed, usable v8
`standard-flat` preset reports. Older report schemas and explicit case-path
reports can be valid historical evidence while remaining unsupported by that
tool. MSL must not rewrite their schemas, reimplement its application-only
checks, or schedule recalibration merely to get past that format restriction.

Support two explicitly labelled import/application routes. Current supported
reports use the native report reader and application dry-run. Existing
pre-calibrated cases, including cases carrying the accepted Phase 22B.2 v5 block,
use MAPLE's existing authored-configuration route: preserve the actual
`reduced_detachment` block and model settings, perform native case validation
and run preflight, and register the block's identity plus every known original
report, artifact and source reference. Preserve missing provenance as unknown.
This route does not silently copy unsupported reports into new target cases.

The imported case's validation does not establish the native application-only
report self-consistency, quantile-bin or hop/impact checks. Show that scope and
the recorded applicability decision; do not label it equivalent to a validated
v8 report application. An unchanged accepted calibrated case can be reused
without fitting again. MSL does not transfer unsupported reports into new
cases. A user may deliberately author known values in a target case through
the native configuration route; that case then has the same disclosed
authored-block validation scope. Missing values must not be inferred from an
unsupported report. Format age alone is not evidence that the calibration is
physically invalid.

For this route, consumers bind the actual authored block hash and available
report identity, rather than inventing a modern report identity. An unchanged
already-applied report is a native no-op and must not create a duplicate case
revision. Every new campaign attempt gets a fresh exclusive native output path.
Record case-owned activation/envelope policies and both tolerances, and display
source drift separately from a report's stored calibration identity.

### Manual wind parameters

MSL must also let users prescribe arbitrary values for the reduced-wind
parameters instead of requiring a fitted calibration. Provide a manual
parameter option alongside the saved-calibration workflow, with direct numeric
entry and visible units:

| Parameter | Meaning | Units |
| --- | --- | --- |
| `u*it` | Impact threshold friction velocity | m/s |
| `C` | Reduced transport coefficient in the native closure | Dimensionless |

User decision, 4 December 2026: preserve the production `impact_only`
approximation. Do not provide a manual `u*ft` field in the MSL reduced-wind
parameter editor, because the fluid threshold is not used to activate this
mode. Help must state this approximation plainly; the MAPLE Word methods
manual must explain it in the reduced-model section.

Arbitrary means user-chosen values rather than a fixed preset list or a
mandatory fit. Preserve entered precision and apply the owning native numeric
and physical-input validation; refuse unsupported values with a reason rather
than silently rounding, clamping, substituting or recalibrating them. Keep the
impact threshold and transport coefficient in their existing native roles.

Show each parameter's source and whether the selected native path actually
uses it: saved calibration, native calculation or manual entry. A user may
prefill a manual set from an existing calibration or case. Editing a fitted
value creates a new prescribed parameter-set identity, retaining the original
report as its parent where applicable; the modified values must not inherit
the original fit's acceptance, measured uncertainty or validity claim.
Manual entry itself requires no calibration campaign and must never trigger
one. Unknown/unmeasured evidence remains explicit; do not manufacture report
identities, measured ranges or uncertainty to fill a calibrated schema.

Keep prescribed sets in the persistent library and bind the exact resolved
values, parameter sources, native model/law selection, units, provenance and
any original report to the case, run, checkpoint and exported results. A
parameter change is a scientific case change, not the execution-budget
amendment described above. Ordinary restart retains the saved parameters;
changed physical parameters require a new case/run or a separately qualified
explicit scientific continuation, never a silent replacement on resume.

The inspected native reduced schema already has scalar `coefficient_c` and
`impact_threshold_m_s` inputs for one mixture, but also requires calibration
metadata. A truthfully labelled manual parameter source needs an owning native
authoring contract; MSL must not masquerade prescribed values as measurements.
No direct fluid-threshold override or new fluid-initiation interface is required
for the MSL reduced parameter editor.

Under `impact_only`, local shear strictly above `u*it` can permit new reduced
detachment even from rest and even below `u*ft`, subject to the other native
detachment/supply conditions. At or below `u*it` the new reduced source is zero;
existing mobile sediment still follows native routing/deposition. This
approximation has no separate fluid-initiation gate and retains no
initiation/continuation hysteresis. The fluid threshold's role in other native
wind physics remains unchanged. Reduced-only parameters must not be presented
as active in an incompatible native wind mode. The manual-source authoring gap
remains implementation work, not a reason to force an unnecessary calibration.

## Phase 1 Case designer

Build the project/case library, mode selector and landscape editor. Users can
create or import terrain, set grid geometry and masks, define boundaries,
sediment classes and stratigraphy, configure soil layers and starting water,
and place prescribed or growing plants as appropriate to the mode. Maps and
cross sections preview the resolved inputs, with units and validation beside
the relevant controls. Latitude belongs to the MAPLE case.

Cases are editable templates. A launched run keeps an immutable copy of its
resolved case and source/runtime selection. Duplicating a case creates a new
variant without changing earlier runs. Advanced native settings remain available
under their owning model, with no GUI-authored replacement physics.

Include the calibration library and case-to-calibration links here. Selecting
reduced wind first searches existing reports and previews native compatibility
checks and the proposed application. Preserve the native distinction between
choosing reduced physics and applying its calibration. Persistent-water wind
profiles display the temporary dry-wind approximation, including its missing
wetness suppression, while preserving the actual SYRUP water inventories.

Provide the manual `u*it` and `C` fields and saved parameter-set selector here.
Omit a manual `u*ft` field from the reduced editor. Preview the resolved values,
their sources and their role for the selected native wind path, with a clear
impact-only explanation. Preserve the user-entered set on save/reopen without
claiming that it came from a calibration.

Acceptance: each of the five modes has a complete input workflow; native
validation detects incompatible choices; save/reopen preserves resolved values
and referenced inputs; local and remote file locations are clear. Establish the
shared case/job identifiers and worker API design in this phase, without starting
transport merely to preview a case.

## Phase 2 Scheduler

Provide a table editor and visual timeline for reusable wind events, rainfall,
weather and interevent plant/water controls. Preserve the separate existing
sequential-event and nominal-daily schedule meanings. Display input forcing,
required recession and actual realized intervals distinctly. Future recession
duration is unknown until the native model determines completion.

Transport is sequential. Rain stopping does not mean the water event has
finished. Evaporation, transpiration and growth follow the selected native
interevent/daily contract with no catch-up over transport duration. Keep nominal
calendar dates and physical elapsed seconds visible. Output capture and
checkpoint cadence are independent settings.

Calibration campaigns are a separate job type using native campaign controls,
not additional wind/rain events inside a scientific run. Users can queue new
campaigns, inspect an existing matching job and select a reusable result. The
calibration protocol and fitting/acceptance laws stay with MAPLE.

Acceptance: import/export preserves schedule identity and event order; the
preview matches the resolved native plan; unsupported overlaps or calendar
fields refuse rather than shifting forcing. Changing mode revalidates the
schedule without silently dropping events or changing enabled processes.

## Phase 3 Run setup and restart

Implement the local/remote worker connection, machine capabilities, CPU/GPU
selection, resource admission, input/source locking, durable job supervision
and execution adapters. Users validate, launch and inspect a run's checkpoint
history from this workspace. Phase 1's API design becomes an operational service
here. Keep each run on its original compatible model sources and environment.

Show the supported restart level for the exact mode, storage, backend and
configuration: no restart, accepted event/day boundary, or native active-event
safe point. Label the simulation time and next operation in every restart
choice. Distinguish continuing a saved active event from starting an unfinished
event again at its preceding accepted boundary. Diagnostics and movie frames
must never appear in the restart picker.

Implement pause only at native safe points that can produce a validated
checkpoint. A graceful-stop request waits for the advertised safe point; a force
stop preserves the last published checkpoint and reports incomplete work.
Configure history capture and its storage budget before launch, since Phase 5
cannot recreate unsaved physical states.

Where an active-event checkpoint is unavailable, graceful stop may have to wait
for the event to complete. Show that limitation before accepting the request;
force stop returns to the last accepted checkpoint and loses uncheckpointed
work. Calibration campaigns likewise advertise only the native progress-recovery
or continuation capabilities they actually support; recovery of evidence is not
proof that an incomplete fit is usable.

Use the same supervisor for calibration jobs. Check the registry before
reserving CPU/GPU resources, join a matching existing job instead of launching a
duplicate, and record input/source/result provenance at publication. Ordinary
run preflight verifies the selected calibration without scheduling a new fit.

Provide the visible **Limits and resources** editor and the limit-failure
recovery screen described above. Resolve and enforce the same policy in local
and remote workers; save/reopen and run manifests must retain the effective
values. Restart with amended budgets is a named continuation operation, not an
implicit change of the locked scientific configuration.

Acceptance: local Windows and Linux CPU launches, each advertised CUDA route,
remote macOS/Windows browser reconnect, worker failure reporting and advertised
restart paths pass their checks. On a multi-GPU host, qualify independent jobs
on explicitly assigned devices and prevent conflicting allocations. Native
Windows versus a Windows-hosted Linux worker is a packaging selection before
that platform gate, not an implied result. Fresh-process continuation must match
an uninterrupted control
within the owning model's accepted criteria, with no repeated accepted rain,
export, water withdrawal or plant growth. Full five-mode restart remains open
until the integration gaps below are independently accepted; a disabled button
does not complete that requirement.

Calibration acceptance includes importing an existing complete report, reusing
it without a native calibration call, detecting a matching active job across
reconnects, refusing incompatible or unusable reports, preserving distinct
reports with the same native label, and binding every consumer to an immutable
result. A new target terrain/output path must not itself cause recalibration.
Also qualify import/reuse of a case carrying the accepted Phase 22B.2 v5 block, an
explicit-case report retained as evidence, and a pre-calibrated case without a
complete report. Verify that each keeps its actual identity, validation scope
and known/unknown provenance, without an implicit rerun or format conversion.

Manual-parameter acceptance: after the required owning interfaces exist,
verify actual native consumption of the exact entered values, not just form
echoes. Cover manual save/reopen, preset/report-prefill followed by editing,
truthful provenance, unsupported inputs, activation-role visibility and zero
calibration invocations. Check that the reduced editor offers `u*it` and `C`,
has no manual `u*ft` field, and explains the preserved impact-only rule. Verify
checkpoint recovery retains the chosen values
and refuses silent scientific-parameter changes during a resource-only retry.

Limits/recovery acceptance: exercise representative time, host/device memory,
cohort/work and output-budget failures on each relevant advertised core path.
Verify that changing an exposed supported limit reaches its actual enforcement
point. Fresh-process restart from the last durable checkpoint, including a
supported resource-budget increase, must match the uninterrupted continuation
under the owning acceptance criteria. Inject failure during checkpoint
publication and retain the previous accepted checkpoint. Cover missing/invalid
checkpoints, incompatible amendments and exhausted host/OS ceilings truthfully.
No test may relax conservation or mark a guard stop complete to make recovery
pass. Existing incomplete restart profiles retain their documented gaps.

## Phase 4 Run monitor

Provide the run list and per-run dashboard: active process, native physical
clock, nominal date where applicable, event cursor, accepted steps, heartbeat,
CPU/GPU/memory use, latest recorded maps and budget diagnostics. Report the
native failure reason and retained evidence when a job stops. An unknown
completion time must remain unknown rather than becoming a misleading percent
or ETA.

Keep connection status, process liveness, physical event completion and output
production distinct. Users should be able to see, for example, that rainfall
ended while recession is still active, or that transport completed but rendering
failed. Monitoring reads bounded diagnostics and does not alter solver cadence,
state or completion criteria.

Acceptance: reconnecting reconstructs status; stale telemetry and an actually
failed job are distinguishable; displayed phases/clocks agree with native
receipts; a guard stop never appears as completion. Control actions use the
same supervised job API as Phase 3.

Display effective limits beside usage and remaining allowance, with warnings
and the exact guard/limit failure reason. The failed-run view links to its
latest validated checkpoint and opens the same budget-amendment/restart screen
as Phase 3. Distinguish sampled peaks from exact counters and unavailable
measurements; do not invent an OOM peak that was never recorded.

Calibration monitoring shows native campaign/arm progress, resource use and
failure reasons, plus whether a result was computed or reused. A cached result
must not appear as a newly executed campaign.

## Phase 5 Results studio

Provide maps, cross sections, time series and comparisons across cases/runs.
Offer figure and movie recipes for elevation, bed change, surface water,
layer water, sediment and plant state where available. Users choose recorded
times, reference states, consistent color limits, captions, resolution and
playback timing, then save the recipe and export.

Rendering is a separately supervised task over recorded outputs. Preserve
actual phase labels, nominal dates and physical times; disclose time compression
and distinguish quantities such as stored water depth from volumetric moisture.
Unsaved wind states or plant updates cannot be invented. A rendering failure
must leave the accepted simulation result available.

Acceptance: reproduce an export from its saved recipe and input identities;
confirm units, references, masks and frame times; validate the actual image/video
files. Existing [capture and rendering](scenario_movies.md) and the
[completed scenario movie example](scenario_movies_20261129.md) supply bounded
starting points. Additional capture/output types require their own adapters.

Calibration results include native fit curves, threshold/flux evidence,
reported uncertainty and validity intervals, comparison across attempts, and
the cases/runs consuming each report. Exported figures carry the exact report
identity. Technical/native usability and recorded scientific acceptance remain
separate, without a new GUI-defined scoring or fitting law.

## Restart support audit

Status checked against the working source and qualification records on
2026-12-03 Pacific time. Availability is specific to a configuration and source
lock; no row promises arbitrary hardware, storage, solver or version changes.

| Mode | Existing restart support | Remaining gap for the GUI |
| --- | --- | --- |
| MAPLE | Native wind continuation exists for qualified configurations. Dense reduced wind with fixed base/regional slope has CPU/CuPy restart contracts. A separate Dense NumPy physical primitive can carry prescribed vegetation but omits the scheduler cursor. | The complete plants-present GUI configuration needs explicit continuation qualification. Base/regional aerodynamic and native coupled wind configurations in that contract are inspection-only. Its reduced contract is bounded to a Dense flat pool, one axis-aligned regional plane and the same wind record; older F3/R4b/R4c inspection records are not migrated. Nothing in it is qualified for any site. |
| SYRUP | Native wet-event checkpoints exist, including bounded Dense CUDA floating-soil continuation. Accepted-event/closed-day lifecycle checkpoints exist. Phase 2.5 also qualifies vegetation-bound completed-event/closed-day native checkpoints. MASY's water-only daily CPU API resumes closed days. | These formats and vegetation contracts are distinct. The selected plants-present GUI route needs integration qualification. MASY's daily water wrapper does not resume active storms, and native component support does not establish restart for every solver, soil/storage combination or combined schedule. |
| MAPLE–SYRUP | The historical small Dense NumPy boundary-store prototype passed its scoped restart checks. Separately, the current bare Dense CUDA paired runner saves native state plus the MASY envelope at initialization and accepted event ends. | The historical CPU prototype is not qualification of the current persistent-water paired profile on CPU. The current paired envelope excludes active/pending water, wind-mobile inventory, vegetation, preferential operators and the daily bridge. Its in-storm inspection dump cannot continue the stopped timestep; restart repeats the unfinished event from the preceding accepted boundary. |
| SYRUP–LEAF | LEAF's standalone interevent checkpoint restores plants, native column water, roots, biological accumulators and time. Its separate N15 daily plant interface provides biological snapshots, pending stages and exact external-water pairing. Phase 2.5 also provides the same vegetation-bound closed-parent water checkpoints used by the triplet components. | MSL's shared growing-plant checkpoint/commit manager must bind current native water, plants and scheduler, including a schedule with no wind. The older N15 component is not itself qualification of the current Phase 2.5 integration. This is the same missing implementation as the full triplet, not a separate restart system. |
| MAPLE–SYRUP–LEAF | Native component checkpoint mechanisms exist, including vegetation-bound water checkpoints. | Combined persisted restart is explicitly refused by the current Dense CPU and CUDA triplet sessions; the irregular-terrain triplet runner also excludes it. Implement one MSL checkpoint contract for both growing-plant modes, binding bed, water, plants, active process, scheduler, both clocks and exactly-once receipts. |

The paired run's `active_water_last_accepted_LOCAL_ONLY` files and triplet
diagnostic/movie arrays are inspection outputs. In particular, the current
water2 retry restores accepted wind2 through a specifically qualified legacy
importer and restarts water2's rainfall; it does not resume the stopped storm
timestep. Original wind2 was checked by a fresh-process checkpoint-only round
trip with zero transport; fresh-process continuation was separately demonstrated
on the small fixture. This is not a general NPZ importer. The later donor retry's
explicit source/limiter migration and missing historical prefix accounting
remain part of that run's provenance.

Closing a laptop while the server continues working needs connection recovery,
not a model checkpoint. Restart after a server/process failure does need a
compatible physical checkpoint. Moving checkpoints between CPU/GPU, different
GPUs or machines, changing sources, or changing a run's configuration is not a
general supported migration path; retain each profile's exact guards.
The explicit resource-budget amendments required above are a new MSL
continuation capability to qualify, not evidence that current checkpoint
formats already permit changing their identity-bound limits.

### Restart work within Phase 3

1. Surface existing native capabilities and verify their GUI-to-worker adapters.
   Qualify the prescribed non-growing plants for both standalone modes, and
   requalify a current CPU paired profile instead of relabelling the old
   prototype. Cover each selected paired sequential/daily schedule profile.
2. Implement one combined MSL checkpoint manager for the growing-plant engine.
   Test identical physical checkpoint machinery with no wind events
   (SYRUP–LEAF) and with wind events (full MSL), preserving optional native wind
   continuation, partial accepted subtransactions and exactly-once cursors. A
   whole day is not currently one atomic transaction.
3. For each profile that advertises mid-event pause, add and qualify native
   active-event persistence for wind/storm/recession as applicable, including
   the current paired persistent-water profile if that capability is advertised.
   This is separate from required completed-event/day restart; a profile
   advertising only boundary restart does not claim an active pause point.
4. Qualify local PC packaging and each advertised backend/device restart path.
   Keep source upgrades and checkpoint migration separate from ordinary resume.
   Include restart after configurable-limit failures and the explicit supported
   budget-amendment path for every relevant core configuration.

For Phase 3 completion, every required mode needs an explicitly selected core
configuration with completed-event/day restart on CPU and on each GPU route
advertised by the GUI. MAPLE and SYRUP must preserve their prescribed plants;
MAPLE–SYRUP must preserve its bare evolving bed and selected water/schedule
profile; both growing-plant modes use the same MSL manager. Add separate active
safe-point qualification to every profile that advertises mid-event pause.
Other native algorithms, storage combinations and optional configurations may
remain explicitly unavailable for restart until independently qualified. The
core target does not promise that all possible native configurations restart.

### Restart evidence

- MAPLE: sibling checkout
  [fixed-base and regional restart contract](../../MAPLE/docs/regional-slope-wind/restart-fixed-base-regional.md).
  The [exact physical checkpoint primitive](../../MAPLE/docs/exact_physical_checkpoint.md)
  explicitly omits the active scheduler cursor and is not a universal restart.
- SYRUP: sibling checkout
  [Dense CUDA floating checkpoint](../../SYRUP/docs/subsurface_hydrology/phase2_floating_checkpoint_cuda.md)
  and [accepted-event and closed-day lifecycle checkpoints](../../SYRUP/docs/subsurface_hydrology/phase2_lifecycle_checkpoint.md).
  [Phase 2.5 qualification](../../SYRUP/docs/subsurface_hydrology/phase25_qualification.md)
  adds the separate vegetation-bound profiles; older unpublished wording in
  component documents describes its historical source stage.
  See also MASY's [water-only daily restart](daily_native_water.md).
- Paired profile: [accepted-event restart](paired_terrain_runner.md#accepted-event-restart),
  [historical NumPy boundary-store qualification](dense_boundary_store.md#status-and-scope-october-19),
  [original wind2 verification](../agent_handoffs/tasks/accepted_boundary_restart_20261202/verification.md)
  and [water2 donor retry](water2_donor_restart.md).
- LEAF: sibling checkout [interevent restart](../../LEAF/docs/phase1-interevent.md#restart-leafcheckpoint)
  and [daily plant interface](../../LEAF/docs/masy-daily-plant-interface.md).
- Triplet: [CPU session](daily_triplet.md),
  [CUDA failure and restart](daily_triplet_cuda.md#failure-and-restart) and
  [irregular-terrain runner](terrain_triplet_runner.md). The owning CPU and CUDA
  `save_checkpoint` methods explicitly raise `checkpoint_unqualified`.

Source hashes, exact local upstream revisions and review dispositions for this
audit are retained under
`agent_handoffs/tasks/gui_design_phases_20261203/`. This plan launches no model
or GPU job and changes no scientific parameters.
The user-visible limits and limit-failure recovery requirements are tracked in
`agent_handoffs/tasks/gui_limits_recovery_20261203/`.
The manual threshold/coefficient requirement and native interface audit are
tracked in `agent_handoffs/tasks/gui_manual_wind_parameters_20261203/`.
The superseding impact-only decision and Word-manual clarification are tracked
in `agent_handoffs/tasks/impact_only_gui_manual_20261204/`.
