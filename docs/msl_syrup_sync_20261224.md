# SYRUP main integration in MASY/MSL — 24 December 2026

This update consumes committed SYRUP main `35c3da19b0e98bc3d0d36906cf9aa4ae77d9550d`.
Its source is the published `2b6ae4e` release: package
`c3dd07ddc8849f8781500964995233bc2daf61a5262868da5ae64bf119a63581` (204 files).
MAPLE remains `4b90cbaf31bf611e318fa2995bd161a97e92b6ca`, package `273e62b5…`.
The genuine existing MAPLE reference materialization `eb5779e9…` is used; its
actual descriptor pins equal the preceding accepted bundle's pins. No package
is installed, metadata fabricated, or old running source changed.

SYRUP main consolidates reviewed thin-soil and representable-zero capacity
handling, subnormal sediment partition conservation, explicit source-migration
helpers and donor-default compatibility. These are native upstream changes;
MASY delegates to them. Old source locks, case revisions, checkpoint identities,
solver parameters and scientific policies retain their meanings. A source helper
present on main does not grant migration of an arbitrary historical checkpoint.
The upstream full default suite still has its documented six baseline failures;
this update does not claim full-suite, large-domain or GPU qualification.

## Authoring and current water case-loader checks

The current SYRUP file-case profile requires an explicitly imported elevation
and refuses MAPLE's `periodic_ramp_aerodynamic_detrending` route. Those are
qualified case-loader restrictions, not a change to MAPLE terrain generation
or wind equations. The independent native APIs have their own supported scopes.
The case loader starts with bare vegetation; shared plant initialization needs
its runtime adapter. MSL preserves prescribed plants instead of removing them
when reporting that restriction.

MSL now shows **Water case setup** separately from case-input validity. It calls
SYRUP's bounded, read-only `inspect_headers` and owning fixed-base admission-record
check on the actual native MAPLE resolver result. Both independent refusals are
listed, with links to their controls. The header gate reports its first refusal;
correct it and validate again to check later requirements. Fixed-base eligibility
is checked independently. The GUI does not transcribe a second set
of scientific admission rules, rasterize generated surfaces, change boundaries,
strip plants, compile a new bed or launch transport to make a case pass.

A generated sloping case can therefore have valid MAPLE/soil/plant inputs and a
real MAPLE terrain preview while its current water file-case setup is blocked.
The validation badge says **Inputs valid · water setup blocked** and explains
which operation each finding blocks. Preview keeps its own validity and stale
labels. For an admissible imported case, **Initial water case-loader checks
passed** still requires full native admission at run setup. It never means a
qualified combined run, and `execution_ready` remains false in this GUI phase.
Wind-only MAPLE has no water-loader check. Native refusal text and saved inputs
remain intact; no automatic Save occurs.

## Separate fresh CPU checkpoint source contract

`masy.dense_reconciled_checkpoint.reconciled_checkpoint_scope(profile)` reuses
the existing bounded typed-input/native-physical/passive-boundary codecs for the
exact new source pair. It admits only the already declared bare aerodynamic
Dense NumPy route and unchanged exact native field lists. The old
`dense_current_checkpoint.current_checkpoint_scope` remains pinned to its
original SYRUP `7c3a2d6c…` package. Both are closed code-owned source contracts;
callers cannot supply arbitrary package digests. The full actual MASY source
identity, native class/constructor bindings, scope lifecycle and all byte/memory
bounds are rechecked as before. Wrong sources refuse before decoding.

No wire format is changed and no old record is rebound. Passive restoration
exposes no public continuation method. These fresh CPU component checks do not
qualify GUI production restart, active events, growing plants, coupled planar
beds, native COMSALT water handoff, windowed storage or GPUs.

## Verification and deployment

The isolated integration task records genuine source verification, unchanged
native field census, fresh original/physical/passive CPU restoration, preservation
of the previous source contract, actual small CPU wind–water–wind–water parity,
upstream current-bundle imported-case compilation/loading/native exchange and
explicit CPU thin-soil/subnormal/donor regressions. GUI checks cover generated
and imported terrain, preservation of prescribed plants, separate simultaneous
loader blockers and a successful native planar preview. Browser tests and exact
source-only independent Claude reviews are retained with their real results.

Evidence, commands, source manifests, process identities, failed attempts and
review dispositions are archived locally under
`agent_handoffs/tasks/syrup_masy_msl_sync_20261224/`. Saved scientific payloads
remain local. Accepted GUI rollout uses a consistent independent copy of the
latest saved library, preserving older servers, libraries, native jobs and locks.
