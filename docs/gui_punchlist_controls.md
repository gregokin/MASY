# MSL punch-list controls — 2026-12-07

This authoring update passed independent source review. Local checks establish
authoring behavior, not a qualified transport, restart or GPU profile. Review
findings and verification receipts are retained under
`agent_handoffs/tasks/msl_gui_punchlist_20261207/`.

## Saving and choosing a library

Case Save is available in the sticky case toolbar and inspector bar, with
unsaved, saving, saved-revision and failure status. Ctrl/Command+S finishes the
focused control before saving. Prior versions remain available through Versions.

**Library location…** browses directories on the execution worker, within its
configured `--library-root` directories. The default root is the initial
library’s parent. This chooses future case/schedule storage; it is independent
of a ZIP download destination. The worker path is visible in the header. On a
remote setup it belongs to the Linux worker, not the laptop.

Create uses a new/empty directory; Open accepts a compatible existing library.
Existing files are never overwritten to create a library. A library contains
`library.sqlite3`, immutable revision records and content-addressed source blobs.
A case name such as `test2` is a named database record, not a `cases/test2`
directory. Old native folders can be imported with **Import existing case
folder…** from local uploads or configured read-only worker import roots.

An explicit checkbox copies the current saved case to a different library,
including source assets, the exact bound schedule and parameter/calibration
provenance, including invalidated parent parameter/calibration records and their
reports/checks. It creates a new case identity and records its source. It does not
move the original or copy every case automatically. Reopen the old library to
see its original cases. A retained unsaved Scheduler draft must be saved or
discarded before switching.

Library changes are serialized with complete requests. Each page binds its
requests to a library scope token; an old tab cannot write into the newly
chosen library or export a coincidentally matching ID there. Refresh/reload is
required after another tab switches libraries. Case revision guards also remain
in force. Source trees, private/cache directories and symlink destinations are
refused; a path outside the allowed roots needs an explicit worker configuration.

## Importing parts of cases

**Import components…** selects an exact saved source case/revision and one or
more of landscape/sediment/grid/hard bed, Soil & water, plants/biology, selected
wind blocks or an attached sequential schedule. Wind blocks can replace,
append or insert. The Scheduler provides event-level schedule subset imports.

Preview records an exact plan, then Apply saves a new target revision. Changing
the selection requires another preview. Target/source revision identities,
native source identities and asset hashes are guarded at application. Required
source assets and CSV metadata companions are namespaced to avoid replacing
unselected assets. Unselected documents retain their exact bytes. Selected
documents may be re-rendered, which can remove comments.

Plant-only imports require matching grid/boundaries. Native validation reports
other dependency conflicts; incomplete authored drafts can still be saved but
remain visibly incomplete and never execution-ready. No array is resized to
hide a mismatch. When landscape seeds differ, the user must choose the donor
global seed or retain the target seed and regenerate the imported recipe.
Changing the global seed can affect other stochastic consumers, and is stated
explicitly. Later changes invalidate current calibration-application evidence
through the existing input-identity check; old evidence remains in history.

## Grain sizes, wind and water

Grain-class diameter, minimum and maximum are entered in **µm**. YAML and the
native API retain **metres**. An exact decimal shift avoids multiplication
round-off for ordinary values; an unchanged value does not rewrite the document.
Optional `null` and non-numeric stored values cannot accidentally be entered as
metres beneath a µm heading. A non-number is shown explicitly as stored and
requires a numeric replacement in µm. If metadata changes while text is pending,
the old text and its unit remain visible with a discard action.

**Reduced (detachment–transport–deposition)** is the display label for native
`aeolian_process_mode.mode: detachment_transport_deposition`, already MAPLE’s
default. **Bed entrainment law** is the separate `detachment_source.mode`.
Selecting the process does not choose the reduced C/u*it law. **Prescribed
lift-off rates** means rates specified directly; it is not manual C/u*it entry.
The reduced law still needs its native mode plus a calibration/manual parameter
source. No source or physics choice changes automatically. The new composed
profile exposes native activation policies and the verified production default;
legacy impact-only records remain exact. u*ft is computed through native fluid
settings, with no unsupported direct-value field. See
[the current integration](current_masy_msl_20261210.md).

Soil & water shows actual native constructor defaults as defaults, without
writing them into the case until edited. Native parameters that require user
input remain marked **required; no native default**. Mode-required/refused
diffusion parameters are labelled; conflicts are preserved for correction.
There is no approved universal soil preset in this update. Layer values,
interface values and scalar parameters retain their distinct native shapes.

## A hard bed under sediment

Terrain exposes MAPLE’s native `fixed_base`: uniform datum, planar bed, or an
imported elevation source. The form keeps required numeric values explicit.
`sediment_input: thickness` means topography is thickness above the base;
`total_surface` means topography is world elevation and native subtraction
derives thickness. Negative thickness is refused, never clamped.

Preview calls native fixed-base builders/resource admission and regional-slope
initializers in compiler order, and distinguishes world elevation, base and
sediment thickness. The cross-section shows the hard bed and map readouts give
base/thickness. It is an initial authoring preview before relaxation and
voxelization. Masked/footprint preview remains unsupported, with an explicit
refusal. Imported-base transform qualification remains native.

A **nonerodible bed limits sediment availability**. It does not select
impermeable drainage. SYRUP owns water; authored soil-depth guides do not prove
a qualified mapping between soil depth and the evolving erodible bed. The
separately qualified shallow-profile option does not bind a GUI-authored case automatically. See the project’s `docs/shallow_fixed_bed_20261207.md`: that profile has explicit basal-drainage decisions and its own source pair. The generic GUI adapter uses its configured source trees and does not select or qualify that run profile.

## Generating and choosing plants

Plants → **Design plant population…** loads an explicitly supplied native
species catalog, then exposes per-species cover (%), canopy-diameter mean and
standard deviation (m), overlap, seed, measurement settings and generation
budgets. The worker also exposes its max_generator_species limit in Service
limits; an oversized catalog is refused without dropping species. MSL supplies no biological traits. An existing age rule is preserved;
the native default age distribution comes from each species’ life expectancy.

Generate calls LEAF’s native population generator. Requested cover is **native
per-species union cover over the full domain**, within the visible tolerance;
it is not a sum of crown areas. Overlap allowed/disallowed follows native rules,
and periodic axes retain native wrapping. The dialog shows measured cover and
plant counts, native positions over initial world elevation, and the previous
successful layout. The same recipe/seed reproduces the layout. **New seed and
generate** changes the visible seed explicitly. A failed attempt retains its
last success and failure evidence; changed recipe/catalog inputs must be
generated before use.

**Use plants and save** explicitly replaces current vegetation in a new case
revision; original plants remain in history. It stores the native CSV, its
metadata companion, the canonical catalog, accepted recipe and source-bound
origin receipt. Unreferenced files from the previous generated trio leave only
the current asset list; old versions and their blobs remain intact. Current
manual edits are not certified by the historical origin receipt. Saved CSV establishment anchors remain `SURFACE`; only a display copy
is resolved for preview. Regenerating after reopening a library or restarting
the GUI creates a fresh session receipt; the same seed keeps the same layout.
Actual MAPLE initialization resolves the saved anchors
against its initialized/relaxed bed. This works for prescribed plants as well as
growing-mode inputs, and advances no time, growth or transport.

**Edge buffer is not implemented.** Native LEAF has no inset placement law.
Whether a buffer applies to plant centres or canopy edges, how it affects the
cover denominator, and what it means on periodic axes require an explicit
scientific choice/native extension. MSL does not invent those rules.

## Schedules and remaining phases

The [sequential scheduler](gui_schedules.md) provides normal event/interval
fields, Save/status, immutable versions, old-version reload, JSON import/export,
event subset import and exact case attachment/detachment. Drafts may be saved incomplete;
the existing `DenseSchedule` validator controls valid meaning and canonical
hash/normalized record. Attach requires valid inputs and matching wind/water
mode flags. Case exports include `msl_schedule.json` when a schedule is bound.

This schema has no absolute calendar, daily/interevent, E/T or growth periods.
Recession guards are failure limits, not predicted duration. Wind settlement
and physical water completion determine realized elapsed time. Schedule attachment
is authoring metadata; it does not replace native wind forcing, bind a runtime
profile, launch jobs, rerun calibrations or qualify combined restart. Run limits,
checkpoint recovery, monitoring, movies and figures remain later GUI work.
