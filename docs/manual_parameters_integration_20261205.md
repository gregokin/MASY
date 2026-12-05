# Native manual reduced-wind parameters — 2026-12-05

Accepted for bounded Dense bare-terrain CUDA execution and accepted-boundary
restart. The [qualification record](manual_parameters_integration_20261205_qualification.json)
binds the actual sources, independent review, immutable runtime and checks.
No old run or checkpoint is upgraded.

MAPLE main `38eb2f79f79c2fe9e506a2bbedec56404153d575` adds a native manual
parameter route. MASY composes it with the previously accepted terrain and
passive-water extensions under a separate source profile. MAPLE main remains
independent; old runtimes, source locks, active jobs and checkpoints keep their
original identities. No old checkpoint is migrated or rebound.

A reduced model can prescribe its two parameters in native `model.yaml`:

```yaml
detachment_source:
  mode: reduced
reduced_detachment:
  parameter_source: manual
  coefficient_c: 3.0           # illustrative, not a recommended value
  impact_threshold_m_s: 0.2   # m/s; illustrative, not a recommended value
  activation_policy: impact_only
```

These are explicit finite positive values, without calibration defaults.
MAPLE validates the complete case and executes the same impact-only law as
before. MASY does not implement a second parameter schema or wind law. Manual
values have `calibration_applicability: not_assessed_user_prescribed`; they do
not inherit fitted intervals, uncertainty, acceptance or calibration metadata.
The optional native `parent_calibration_reference` is historical text only.
Omitting `parameter_source` retains native calibration behavior. Native report
application can replace a manual block with genuine validated calibration
content, and MSL retains the prior parameter-set history without refitting.
There is no unused u*ft field or new initiation/continuation approximation.

## Separate coupled runtime

The new explicit runtime is `manual-terrain-cuda`; its public command is
`run-manual-paired`. It supports both native manual and native calibrated
reduced blocks. Input schema remains `masy.paired_bare_inputs.v2`: the native
parameter file already belongs to its hashed inputs. This bounded runner
requires `detachment_source.mode: reduced`. It preserves the current native
hydraulic parameter controls and existing Method 5/windowed restrictions.

| Component | Profile |
|---|---|
| Native source | `native_maple_terrain_20261205_case_latitude_cuda_v1` |
| MASY runtime | `masy.paired_bare.manual_20261205.cuda.v1` |
| Wind adapter | `masy.sequential_bare_terrain.manual_20261205.cuda.v1` |
| Coordinator | `masy.paired_terrain_runner.manual_20261205.cuda.v1` |

Preparation takes an independently accepted provisioning qualification payload;
the portable qualification summary is evidence, not that provisioning payload.
Use the existing MAPLE CPU interpreter for the wrapper commands; the immutable
lock selects its recorded CuPy interpreter and physical GPU.

```sh
/home/okin/MAPLE/.venv/bin/python -I -B tools/masy_triplet.py prepare --runtime manual-terrain-cuda --qualification QUALIFICATION --qualification-sha256 SHA --destination NEW_CODE
/home/okin/MAPLE/.venv/bin/python -I -B tools/masy_triplet.py verify --runtime manual-terrain-cuda --lock LOCK --lock-sha256 SHA
/home/okin/MAPLE/.venv/bin/python -I -B tools/masy_triplet.py run-manual-paired --lock LOCK --lock-sha256 SHA --inputs INPUTS --inputs-sha256 INPUT_SHA --output NEW_OUTPUT --run-dir PRIVATE_RUN_DIR
```

The source lock binds the exact composed MAPLE/SYRUP/MASY and LEAF versions,
full source/package manifests, actual module origins and interpreter. The
standalone MAPLE main commit alone is insufficient for the coupled interface.
No environment is installed, dependency is silently upgraded or GPU is
selected automatically by these commands.

## Restart and provenance

Accepted-boundary restart adds `--restart-from ENVELOPE --restart-sha256 SHA`.
The new runner includes MAPLE's actual reduced-parameter signature in
`masy.paired_restart_identity.v2`. It binds source, C, u*it, activation policy,
optional parent label and complete calibration content. The admitted native
configuration must also match the native scheduler's parameters. Native
checkpoint restoration is refused on any identity change, before restoration
or transport; bounded cold setup/device preparation can already have occurred.
Historical profiles retain identity v1 and their original source pins. Their
accepted locks cannot be retagged to the new profile.

Setup publishes the native parameter signature. Each wind receipt publishes
MAPLE's native `reduced_source_evidence_record` from the actual summed block
accounting, including the authoritative model.yaml hash and case identity.
Manual zero excursion counters mean no calibration was assessed; the native
unassessed label accompanies them. Calibrated counters retain their actual
native meaning. `resolved_config_sha256` is null for this scheduler-level
receipt because MASY does not publish a native public-run resolved YAML there;
the complete config hash and source/case/parameter identities are retained.

The physical genesis is a separately hashed, validated initialized landscape.
Relaxation does not depend on the wind reduced parameters; using identical
landscape genesis for equal-valued manual/calibrated test cases is intentional.
It does not confer calibration acceptance or allow bed reconstruction at a
handoff. The native evolving bed and every real water inventory remain the
authorities across wind, water and restart.

This does not add active-event restart, old-checkpoint migration or permission
to change parameters mid-run. A run stopped by a resource limit is incomplete and grants no acceptance. Existing accepted
checkpoint boundaries remain recoverable under their exact qualified identity.
The persistent-water dry-wind approximation still omits moisture suppression
and preserves real SYRUP water accounting; no water reset is introduced.

## MSL Phase 1

No GUI redesign or library migration is needed. Its existing manual-set fields
already match native MAPLE, and capability detection selects the current clean
committed source. The running worker detects support after refresh. Positive
native authoring validation covers a case with reduced physics selected,
manual provenance, terrain preview and replacement of the manual block by
applying a validated native calibration report without a campaign. Entered text and native numeric values
remain separately retained. Attaching a set still leaves wind physics selection
explicit. The original Phase 1 qualification stays bound to its original
revision. GUI authoring validation grants no transport/restart capability.

Qualification is limited to the explicit checks and source pair in the final
record. No new growing-plant, large-domain, CPU coupled-run, windowed coupled-run,
active-event restart or scientific calibration acceptance follows from this
manual-parameter integration. Actual saved model payloads remain local;
independent Claude reviews receive source only.

## Verified source pair and checks

The composed MAPLE commit is `19b6836bf703ab459b4adf39ec03ad0901e0a13e`,
SYRUP is `f33c8acd0b4f09e2f405f9c2334af4488c3a825e`, and tested MASY is
`3f437c95b80a7fe139b2b41dc383340472237c75`, each published on
`integration/masy-manual-parameters-20261205` in its owning repository.
The MAPLE package is `89034bcb204de556c75516523eff8d63c4766dcf699cc27b99f7bfecce847de7`;
the exact four-source lock is
`cf18d02af1189a067b153a2b678444b699aa7e97f3093045407430707be44a99`.
A later documentation receipt does not retag that tested implementation.
The accepted local provisioning payload is
`agent_handoffs/tasks/manual_parameters_integration_20261205/public_runtime_01/qualification.json`.

The 128-cell public GPU manual and equal-valued synthetic calibrated runs both
completed wind–water–wind–water. Their 49 saved arrays, native clocks, accounting
and counters matched exactly, while parameter/case identities and provenance
remained distinct. A fresh process resumed the manual case after water 1,
executed only wind 2 and water 2, and matched all 49 saved arrays plus native
bed/routing/configuration, clocks and scalar accounting. The diagnostic movie
counter is excluded from restart equivalence. Native water and class audits
closed; wind retained real surface water bitwise, with no reset.
These synthetic checks establish source compatibility and bounded restart,
without measured-calibration or large-domain acceptance.

Focused checks passed: 186 native manual CPU tests; 20 passive-water/native
windowed checks; 3 genuine source-admission checks; 4 native MASY parameter,
provenance and restoration-guard checks; 17 paired/profile/restart controls;
27 GUI authoring/HTTP tests; and 11 native GUI API checks. Native windowed
checks do not qualify windowed MASY coupling. An additional standalone MAPLE
public-run suite exceeded its external 180-second harness budget after 15
completed checks and is not counted as a pass. The actual MASY public paired
and restart checks above completed under their separate 600-second wall guards.
Raw attempt receipts, source manifests and saved physical results remain local
under the task directory; only verification metadata is published.
