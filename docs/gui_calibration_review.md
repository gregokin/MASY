# MSL full punch-list revision for review

The case designer now provides existing-calibration browsing and new immutable
calibration requests, alongside all previously delivered punch-list controls.
No normal supported workflow requires YAML/JSON block editing. The optional
synchronized YAML view and original native validation remain.

## Review the new controls

- Wind parameters → Saved calibration → **Use an existing calibration**: compare
  engine, all grain diameters in µm and fractions, C/u*it, turbulence, date, actual
  campaign source versions, usability and missing historical metadata. Validator
  source versions are distinct from campaign source provenance. Original reports
  remain immutable; native preview/apply decides applicability.
- **Run a new calibration for this case**: choose a reference engine, edit grain
  rows or **Match current case**, then use individual fields, tables and native
  choices for campaign/reference settings and resource allowances. Native legacy
  calibration uses its explicit standardized dry, bare, flat periodic fixture;
  case/reference differences are shown rather than silently flattening the case.
- **COMSALT — standalone MATLAB program**: two worker-side setup fields, Browse,
  discovery, installation instructions, explicit non-model Check, explicit
  Turbulence On/Off and seed. See [setup guide](standalone_comsalt_setup.md).
- **Prepare request**: persist a version-bound case snapshot and resolved inputs,
  then show completed/active matches. Run is separate and explicit. Repeat creates
  another attempt. Durable job status/progress/results/cancel survive browser
  disconnects; old requests, results and attempts are retained. Engineering budget
  changes get separate policy/request identities without invalidating usable
  matches. There is no calibration launch on page open, Save or Prepare.
- Plants → **Design plant population**: edge-buffer On/Off and distance in metres.
  Native LEAF keeps the **whole crown** inside every nonperiodic edge's inset.
  Zero means whole crown inside the domain. Periodic axes wrap without an inset;
  cover still uses full-domain area. Native overlap modes, seed reproduction,
  previous-success comparison and explicit new realization remain. Impossible
  sizes and unattained cover/packing fail truthfully; nothing is clipped/dropped.

The earlier punch-list work remains: sticky Save/status and versions; choose
library directory; import native folders; import components/schedule subsets;
µm grain controls; native hard bed; actual Soil & water defaults/required inputs;
plant generation/visualize/regenerate/save; Reduced label/bed-entrainment help;
verified native u*ft activation/default controls with historical cases preserved.

## Current boundaries

MAPLE native COMSALT campaigns are unavailable because the configured committed
API has no qualified support; dirty upstream work is never used. Standalone
reports remain distinct and cannot yet be applied by the committed MAPLE report
reader. There is no fake v8 conversion or automatic manual attachment.

Production run setup, transport/growth, physical restart and results/movie
workspaces remain later GUI phases. Offline calibration arm evidence is retained,
but this adapter does not offer physical solver checkpoint continuation.
COMSALT stays external to Git/distributions/case exports.

## Implementation and checks

MSL owns calibration_workspace.py (authoring), calibration_runner.py (requests,
readiness, identity, dedup and job routing), calibration_worker.py (isolated pure
planning, official bundle export and owned job supervisor), and
comsalt_adapter.py (external program I/O only). All physics remains upstream.
Native LEAF owns buffer placement (LEAF commit 5b6ade5). Source-only independent
Claude reviews and Root findings/dispositions are archived under
agent_handoffs/tasks/msl_calibration_gui_20261222/.

Recorded checks include 20 new and 19 existing LEAF tests, 8 original/candidate legacy
state/report/provenance equality cases, 16 calibration runner unit tests, 12 Edge 159
browser interactions, pure native planning/genuine bundle preflight, JS syntax
and 4 bare-MATLAB I/O/timeout/cancel checks. The broader GUI regression result is
recorded in that task's verification receipt. No production simulation, growth,
GPU or actual calibration campaign was launched for engineering.
