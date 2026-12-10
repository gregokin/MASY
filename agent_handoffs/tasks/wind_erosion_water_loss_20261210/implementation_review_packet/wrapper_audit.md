# MASY wind erosion water-loss interface audit

Baseline inspected read-only: clean private MASY `thin_bed_wtw_20261207/masy_worktree`, HEAD `0e66365801fc15fed431d85e8c26cad73a20f26c`. Native API references below are the earlier accepted shallow-basal SYRUP source under `shallow_basal_drainage_20261207/syrup_worktree`. No saved model payload, model/GPU execution or process action was used. Implementation is separately authorized only in the new task's isolated MASY tree.

## Native ownership and insertion point

`src/masy/paired_terrain_runner.py:1166–1218` already has the correct transaction order: finish pending recession, require a native boundary, execute/finalize native wind, stage native water/bed handoff, adopt, check the native bed inventory, retain receipts, then complete any native surface-return recession. The terminal WTW wind follows this same path; accepted-prefix/checkpoint publication happens only after `wind_event` returns (`:1614–1636`).

The new policy belongs at native `start_wind_boundary` (`:1439`) and `stage_wind_handoff` (`:1185`), with historical hooks returning `{}`. MASY must not compute moisture, overlap integrals or debits. Native staging already sees the unmodified pre-wind root water/column and the original/final bed (`floating_wind_handoff_cuda.py:434–480`); it can integrate the approved NET boundary erosion using the pre-wind layer profile without a wrapper water copy or per-block hydrology step. Deposition adds no water. Retain the existing survivor remapping semantics; changing the vertical profile remapping is not part of this option.

Native implementation agent confirmed proposed public keywords `soil_water_policy='preserve'|'remove_net_erosion'` at initial-boundary creation and stage. Selected mode must be bound to genuine `WindContext` and its restored record. Preserve mode omits new native record/ledger fields to retain the default vocabulary; missing old policy means preserve. Remove mode adds native `water.soil_water_policy`, a bounded `water.wind_erosion_loss` receipt with `loss_m3`, and optional lifetime `wind_erosion_loss_m3`. These are owning-extension commitments, not already present baseline APIs.

## Input and profile isolation

The baseline validator admits an exact control-key set (`paired_terrain_runner.py:264–270`), and shallow soil controls must equal the existing `SHALLOW_SOIL_CONTROLS` (`:52–53`). The temporal `scenario.csv` header is also closed (`:365–375`). Do not extend either old vocabulary silently or add this physical option as a temporal control.

Root selected new module/entrypoint `masy.paired_shallow_wind_loss_wtw_runner:main`, profile `masy.paired_shallow_wind_loss_wtw_runner.cuda.v1`, input schema `masy.paired_bare_inputs.shallow_wind_loss_wtw.v1`. Add exact `controls.wind_soil_water_policy` enum `preserve` / `remove_net_erosion` only in that schema; retain the existing WTW temporal schema and three rows. Require an explicit policy and publish its canonical record/hash in the new profile/identity. Old schemas continue to reject the added control. Keep `SHALLOW_SOIL_CONTROLS` unchanged.

The new wind pin module must have a separately named profile and actual new owning SYRUP package hash. Existing shallow pin `440c4444…` at `paired_shallow_wtw_wind.py:14–22` is historical and must stay unchanged. `_source_for_pair` requires the actual source/admission class, profile, MAPLE commit/package and SYRUP package digest (`sequential_terrain_cuda.py:77–97`); do not replace checks with an observed-at-runtime digest or broaden compatibility.

## Accounting and double-count prevention

Storm/recession accounting is occurrence-specific (`paired_terrain_runner.py:1105–1125`). Its `rain_m3`, `drainage_m3`, outlet export, water-occurrence count and sediment exports must not receive this boundary loss. Existing shallow cumulative output already separates native geometry-change bottom export from storm drainage (`paired_shallow_wtw_runner.py:104–115`). The new result must read the separate owning lifetime loss scalar; it is neither `bottom_export_m3` nor a water outlet or sediment export.

Local NET erosion matters even with periodic sediment transport and zero domain sediment export. Never derive water loss from `wind_export_exact`, sum per-step erosion, subtract net deposition, or credit deposited sediment with water. A dry-wind entrainment threshold remains the existing approximation, not a request to zero soil/surface water.

Audit native per-wind receipt totals against the lifetime scalar in the same accepted order, comparing exact float/hex values. Read totals without applying receipts a second time. Preserve genuine recession after any remaining capacity return. The native extension must keep loss and capacity/bottom/surface-return accounting disjoint; MASY must not repair residuals or adjust tolerances.

## Restart binding

`paired_restart.py:176–213` recognizes exact three-event profile/input/sequence families and refuses mixed markers. Add the new family explicitly; leave old families/keys untouched. `_prepare` binds source/input/soil/topology/sequence and family identity before loading (`paired_terrain_runner.py:1387–1405`). Add selected policy and canonical policy-record hash for the new family, plus unchanged shallow soil policy.

The wrapper's baseline `_STATE_KEYS` is closed (`paired_restart.py:37–40,233`). Preserve that set for all old records. The new family needs a finite nonnegative exact native loss scalar in its accepted state. Prefer reading it directly from the native head when saving, validating it against per-wind receipts, and matching it to the native restored head; do not replay the debit or invent a second physical ledger. `save_restart` already publishes native checkpoint first and the envelope last (`:300–336`); restore already binds exact identity and native clock/topology/water totals before installing wrapper state (`:340–366`). Include native WindContext's resolved policy in the new restore checks.

Native lifecycle `_scalar_ledger` has a closed vocabulary (`floating_event_lifecycle.py:570–572,623–638`), balance checks subtract only the existing sinks (`:705–712`), and native restored context also has a closed key set (`floating_wind_handoff_cuda.py:634–638`). Therefore native ledger/balance/checkpoint/record extensions are required; adding only a wrapper flag would either refuse checkpoints or omit the loss from the lifetime identity. Preserve missing-field=preserve only for the old native form, never use it to rebind a remove-policy checkpoint.

## Public cold runtime

No hardcoded runner-name whitelist needs broadening. `triplet_lock.py:41,385–387` accepts a closed MASY entrypoint syntax and bounded explicit qualified roster. `triplet_runtime.py:303–307,334–347` checks membership before returning a bootstrap and before dynamically importing/calling `target(argv, runtime=...)`; actual origins/source checks remain. `triplet_lock.py:30–31,263–274` includes all owning `src/masy` files in source/package census. New files must be committed/included in the new qualification and the new entrypoint listed explicitly. Old locks cannot acquire the new entry automatically. No package install, renaming or relaxed runtime validation is needed.

## Focused checks

- CPU input/profile tests: exact valid enum modes; missing/unknown/null/bool values refused; old schemas reject the new field; old parse results/constants/pins and default `{}` kwargs remain unchanged.
- Handoff contract tests: selected mode supplied at both genuine initial and stage paths; context mismatch refuses; wrapper never performs a water-array mutation or calls a water-loss physics helper itself.
- Restart tests: all accepted cursors including terminal wind; policy/hash/soil family mismatch, stale source/input identity, missing/negative/nonfinite or changed loss total, native context mode mismatch, missing/duplicate per-wind receipts and double-count attempt refused. Save/restore must preserve exact total and receipt order without applying events.
- Accounting tests: new native scalar reported separately from drainage, bottom and outlet exports; preserve mode remains zero; repeated report generation does not mutate native or wrapper holdings.
- CPU public-bootstrap/dispatch metadata test: new explicitly qualified entrypoint accepted; absent roster entry refused; target signature receives runtime. This is interface qualification only. Root must separately execute genuine sealed native CUDA short WTW, fresh boundary restart equivalence, and full-domain initial preflight on the newly pinned source pair.
- Owning native qualification: independent pre-wind multilayer/thin/exposed/deposition/net-zero reference cases, transaction/adoption refusal, exact once publication, checkpoint policy/ledger persistence and default-path parity. No water-with-sediment implementation; that feature is explicitly DEFERRED.
