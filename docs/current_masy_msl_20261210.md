# Current committed MASY/MSL integration — 10 December 2026

This composition brings the accepted MSL case/schedule editor and the committed
paired, wind–water–wind, shallow-soil and wind-erosion water-loss coordinators
into one MASY tree. MAPLE owns wind, sediment and the shared bed; SYRUP owns
water and every water debit. Existing source profiles and locks retain their
original identities. New execution explicitly selects the latest profile.

The native source pair is MAPLE `2ff2477` (published `72ea6e4` block activation
plus the previously accepted passive-water integration) and SYRUP `0cc4cec`
(accepted `800b1af` water-loss/shallow/hydraulic/restart changes, manual source
registrations and a separately pinned descriptor for that MAPLE composition).
LEAF remains `c4a0961`. The source manifests and authentic native bundle are
recorded under `agent_handoffs/tasks/current_masy_msl_integration_20261210/`.
Uncommitted upstream work, including COMSALT development, is excluded visibly.
No editable installation or dependency upgrade is required.

## Wind initiation and continuation

For a configured authored reduced block, the verified MAPLE production default
is `block_initiation_continuation`. At each block entry, native per-cell recent
transport/airborne evidence selects continuation versus initiation, and that
selection is frozen for the block. Initiation uses the native computed fluid
threshold as well as the impact-threshold condition; continuation uses u*it.
C and u*it still define the reduced transport law. Native finalization must
clear this activity before a water event or another wind run begins.

Direct dataclass construction and direct low-level resolver calls retain their
historical `impact_only` default. MSL reports the production resolver default
separately, offers both native policies and records the chosen policy in new
manual sets. Old records remain impact-only, including records predating that
field. Applying a stored set authors its explicit policy; it does not select
the wind process or bed entrainment law automatically.

The committed native schema computes u*ft; it has no arbitrary numeric u*ft
override. MSL exposes the actual fluid-threshold fields and policy choices.
An arbitrary direct u*ft entry remains an upstream extension, not a hidden
unused GUI input. This supersedes blanket impact-only guidance for this new
source profile without changing historical source locks or saved files.

If a legacy case omits its policy and its stored manual reference disagrees
with the current native default, validation flags it. Export labels the record
under `stale_parameter_binding`, and derived copies retain it as history.
The raw case inside export/revision provenance is immutable historical evidence;
read `parameter_binding_status` before treating its reference as current.
An unavailable native default leaves the reference unverified. Users can
reattach the set explicitly in a new revision. No calibration is rerun or
silently substituted.

## Water removed with net wind erosion

The native default remains `preserve`. `remove_net_erosion` is an explicit
option for the separately qualified bare, resident Dense CUDA shallow
wind–water–wind profile. At a genuinely complete wind boundary, SYRUP removes
water from the net eroded top strip using the accepted pre-wind layer moisture.
It accounts for the debit as `wind_erosion_loss_m3`, separately from drainage,
runoff, geometry reconciliation and ET. Deposition adds no water. Water is not
carried with sediment, and surface water is not removed by this option.

Wind still uses the temporary dry-soil entrainment approximation over wet or
ponded cells. The new debit does not add moisture suppression or wind-time ET,
growth or a subsurface timestep. Native capacities, basal drainage, genuine
recession and transport completion remain authoritative. NumPy wind handoff
refuses the removal option; plant/growing-mode qualification is not implied.

MSL authors this choice through ordinary controls in the wrapper-owned
`coupling.yaml`, schema `masy.coupling_controls.v1`. It does not alter the native
`water.yaml` schema. An absent file means preserve. An authored file states its
schema and policy explicitly, and invalid/unknown values are refused.

**Only `run-latest-*` reads and compares `case/coupling.yaml`.** Older commands
retain their original input/manifest contracts; they do not consume this new
file as a policy override. Latest admission requires the file to be declared
and hashed and its value to match the runtime manifest. Removal additionally
requires the shallow three-event input schema. The manifest, native context,
loss receipts and checkpoint ledger all bind the same choice. Loading an old
checkpoint never upgrades its source pair or policy.

## Explicit execution tools

The launcher remains `tools/masy_triplet.py`, using the existing interpreter
with `-I -B`. The new runtime selector is `latest-terrain-cuda`. It has distinct
qualification, lock, native source and bootstrap identities. Prepare and verify
use the existing explicit file/hash arguments:

```sh
python -I -B tools/masy_triplet.py prepare --runtime latest-terrain-cuda \
  --qualification QUALIFICATION.json --qualification-sha256 QUALIFICATION_SHA256 \
  --destination NEW_RUNTIME_DIRECTORY
python -I -B tools/masy_triplet.py verify --runtime latest-terrain-cuda \
  --lock LOCK.json --lock-sha256 LOCK_SHA256
```

Select the required event/soil family explicitly:

| Command | Events and scope |
| --- | --- |
| `run-latest-paired` | Four-event paired bare terrain, native hydraulic settings and manual/calibrated reduced wind |
| `run-latest-wtw` | Three-event bare wind–water–wind with the full-soil depth guard |
| `run-latest-shallow-wtw` | Three-event bare shallow cover with explicit preserve/remove water policy |

Each command requires `--lock`, `--lock-sha256`, `--inputs`, `--inputs-sha256`,
`--output` and `--run-dir`. Accepted-boundary recovery additionally uses the
existing `--restart-from`/`--restart-sha256` arguments and original source lock.
The qualification's entrypoint roster must include the selected runner.
Prepared inputs include genuine initialization and native resource/source
proofs; a GUI case ZIP alone is not a genesis checkpoint or runnable manifest.
No source or completion guard is bypassed to make an input launch.

MSL continues to provide the five authoring workspaces, native initial previews,
case/component/library reuse, calibration provenance and data-only sequential
schedules. The run dashboard, growing-mode scheduling and results work remain
their later GUI phases. This source composition does not declare all five
physical modes, windowed execution or every CPU/GPU platform qualified.

## Verification scope

Independent source reviews and their exact manifests, sessions, process exits,
findings and dispositions are retained in the task directory. Verification
separates authoring/API/browser behavior, native arithmetic/handoff checks,
source/bootstrap verification and actual combined numerical continuation.

The broad MAPLE CPU attempt reached its 30-minute bound: 1,145 passed, 1,101
skipped and 18 failures before interruption, with 420 GPU tests deselected.
The same 18 failures reproduce on untouched committed MAPLE `72ea6e4`.
They are inherited ledger-fixture/API/diagnostic/restart-test/demo issues, not
introduced by this composition; that broad lane is not reported as passing.
Two additional legacy tests need ignored probe sources absent in a clean
checkout. Focused native interaction and actual current-profile checks are
recorded separately; none is a scientific validation or a large-domain claim.
