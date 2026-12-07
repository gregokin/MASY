I've written `pipeline.py`, `case_io.py` and `test_pipeline.py`; nothing was executed, so the tests are unrun and the code is desk-checked only.

One thing shapes everything else: the reference set does not include `masy.paired_terrain_runner` or any native result schema. I could not see how the native result names its per-occurrence exports, cumulative export, or quiet/rain-off flags, nor how null v1 forcing is read. I did not hardcode guesses; those names are bound in the plan and spec, and anything that doesn't match fails closed.

## Interfaces

**`pipeline.py --plan P --plan-sha256 H [--check-only | --once]`**
- **Plan schema** `masy.tripled_rain_pair.plan.v1`, exact key sets throughout.
- **Top level:** `task_dir`, `thread_id`, `codex`, `nvidia_smi`, `python`, `gpu_uuid`, `gpu_idle_max_mib`, `gpu_wait_limit_s`, `poll_s` (≤30), `event_ids`, `sources`, `controls`, `export_binding`, `current`, `baseline`, `cases`.
- **`sources`:** `{path, sha256}` for `pipeline`, `case_io`, `vendor` (the reference `serial_controller.py`) and `supervisor`. `controls` is a free map of further pinned paths.
- **`export_binding`:** `occurrences_path`, `occurrence_id_key`, `export_by_class_path`, `required_true_paths` (quiet, rain-off, …), `cumulative_path`, `class_count`, `unit: "kg"`. Root fills these from the real native result.
- **`current`:** guard and model births, `run_dir`, `guard_exit_path`, `guard_state_path`, `guard_config_sha256`, `lock` and `inputs` as `{path, sha256}`, profile, kind, holder digest, `wait_limit_s` (≤48 h), `settle_s`.
- **`baseline`:** births, `run_dir`, `gpu_uuid`, hash-pinned `guard_exit`, `result` and `launch`, guard config, lock and input hashes, profile, kind `null`, holder digest.
- **`cases`:** exactly two, wind then null. Each has `case_id`, `kind`, `spec` and `guard_config` as `{path, sha256}`, `preflight_timeout_s` (≤900), `validation_timeout_s` (≤300), `overhead_s`, `launch_confirm_s`.
- **No commands in the plan.** The three child commands are built in code: the helper in checkpoint mode, the helper in validate mode, and `supervisor.py --mode spawn --config <guard config>`.
- **Guard config check:** each guard config must be the original 40 h-per-event policy and exactly `[python, -B, case_io, --mode production, --spec …, --spec-sha256 …, --run {run}]`.
- **Fixed output names in `task_dir`:**
  - `state_LOCAL_ONLY.json`, `armed_…`, `terminal_…`, `accepted_current_…`
  - `dispatch_<case>_<role>_…`, `child_<case>_<role>_…`, `complete_<case>_…`
  - `comparison_current_vs_null_baseline_LOCAL_ONLY.{json,csv,md}` and `comparison_higher_rain_wind_vs_null_LOCAL_ONLY.{json,csv,md}`
  - separate stdout/stderr logs per child and per queue attempt

**`case_io.py --mode inputs|checkpoint|validate|production --spec P --spec-sha256 H`**
- **Spec schema** `masy.tripled_rain_pair.case_spec.v1`: `case_id`, `kind`, `physical_uuid`, fixed `profile` and `entrypoint`, `event_ids`, `guard_policy`, `vendor`, `lock`, `inputs`, `base_inputs`, `declared_input_changes` (only `scenario.csv`), `expected_initial`, `hydraulic_identity`, `rain`, `forcing`, `expected_setup_subset`, `setup_absent_keys`, `paths`, `predecessor`.
- **Forcing is fixed in code** and must be restated exactly: rain 1080 mm/h for 600 s over a 360 base; wind 24×300 s at u*=0.8, 90 then 270; null 12×600 s zero shear.
- **Predecessor:** `fixed` (births in the spec, used for the first case) or `pipeline_proof` (second case). The proof carries births learned from the first guard's launch and exit receipts, and the helper re-reads and re-validates every receipt it binds.
- **`inputs` mode is an addition:** host-only, writes nothing, so Root can check the prepared inputs and forcing before arming.

## Findings for Root

- **Export binding is unverified.** Run `--check-only` against the completed null baseline first; it prints the baseline's extracted exports or the reason extraction failed. Arming also refuses if the baseline doesn't authenticate.
- **Exact values only.** Exports must be integers, `"n/d"` strings, `[n, d]` pairs, `{numerator, denominator}` or hex-float strings. Plain JSON floats are refused, so if the native result stores floats, the comparison will stop.
- **Null v1 reading is an assumption.** I read the null file with `SequentialWindOccurrence.read` for both wind slots, because it is the only wind reader in the references. If v1 files don't parse that way, `--mode inputs` will show it.
- **Guard config hash lives in the plan, not the spec.** The guard config embeds the spec hash, so the spec pinning the config hash would be circular. The spec carries the path and the policy values.
- **The proof is not signed.** "Authenticated" here means re-derived from the guard's own receipts and the pinned guard-config hash.
- **Comparison failure stops the pipeline.** If the current run completes but its export accounting or acceptance flags are not accepted, nothing further is dispatched.
- **Queue failure does not block.** After three definite failures (or one ambiguous timeout) the pipeline still proceeds; receipts stay local.
- **A hold stops observation immediately.** The guard keeps holding its model and is never signalled; the pipeline exits and leaves it running.
- **Manifest equality is strict.** Every top-level manifest key other than `files` must equal the base, so a timestamp field in the manifest would cause a refusal.
- **Assumptions about existing runs:** the current and baseline runs are assumed to have been spawn-mode guarded with a `launch.json` carrying `config_sha256`. The fourth event's boundary clock is optional; the first three are required.
- **Cursor check** uses the guard's frozen `event_clock.accepted_prefix` plus the native `accepted_events`, not a separate read of `progress.json`.
- **Reuse:** the controller subclasses the vendor `Controller` for the queue helper, GPU gate, owned-child spawn and journal. The one signalling path, `stop_owned_child`, is overridden and limited to preflight and validation roles.
- **Notifications** are sent for: current complete with comparison, first case complete, pipeline complete with the higher-rain comparison, and every stop.

## Tests not run

`python -B -m unittest -v test_pipeline` from this directory. They use only labelled synthetic metadata and stand-in scripts for the helper, guard, `nvidia-smi` and `codex`.

- **Covered:** every category you listed, including classification, completion and clock gates, dispatch ordering and refusal, exact accounting, source-version qualification, queue retry behaviour and the no-signal check.
- **Not covered:** the native-backed steps in `case_io.py` (bootstrap, `parse_sequence`, `read_restart`, the actual launch) and the real `supervisor.py`. Those need Root's review against the real source and inputs.
