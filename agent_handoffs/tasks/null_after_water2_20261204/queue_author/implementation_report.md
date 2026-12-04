# Serial successor controller — implementation report (source only)

Status: **written, not executed.** No test, command, GPU query, Git operation or
simulation was run by the author. `test_serial_controller.py` has never been run;
it was desk-checked against the controller only. Codex must run it and review
before arming. Nothing outside this directory was written; no reference was changed.

Files (all uncommitted, stdlib only):

- `serial_controller.py` — observer/dispatcher.
- `test_serial_controller.py` — unittest suite (synthetic metadata, injected harmless commands).
- `implementation_report.md` — this file.

## What the controller does

```
python -B serial_controller.py --config CONFIG --config-sha256 HEX [--check-only]
```

`--check-only` validates the config, pinned hashes and fresh output paths and
prints A's birth presence; it writes, dispatches and notifies nothing.

Armed flow (one lease, each step exactly once):

1. **Arm.** `flock` on `task_dir/controller.lock`; refuse if the directory holds a
   previous `armed_`, `dispatch_*` or `terminal_` receipt, if any pinned hash differs,
   or if any preflight/validation/B output path already exists. Writes the exclusive
   baseline `armed_LOCAL_ONLY.json`. An arming refusal exits 3 and sends no notification.
2. **Observe A** (≤ `current.wait_limit_s`, cap 48 h). Reads only the guard exit
   receipt, `run_dir/model/failure.json`, `run_dir/model/result.json`,
   `run_dir/launch.json` and `/proc/<pid>/stat`. Acceptance requires all of:
   - guard receipt: exit schema, `success`/`complete`/`physical_completion_claimed`/
     `sources_unchanged_at_exit`/`ownership_assumed` true, integer `model_exit_code` 0,
     `reaping.verified` true, `violations == []`, no hold/pause/hold error, guard-observed
     native result complete, `policy.fixture` false, `policy.event_ids == current.guard_event_ids`,
     `run_dir` equal, and supervisor/model `(pid, start_ticks)` equal to the configured births;
   - native result: `complete` and `physical_complete` true, no `verification_failure`,
     accepted ids exactly wind_1/water_1/wind_2/water_2 (types wind/water/wind/water),
     `input_manifest_sha256` and `source_lock.lock_sha256` equal to the configured old
     values, sediment budget `closes_within_native_bounds` true with finite residuals
     inside the summed native bound and a valid epoch start;
   - `covers_full_prefix` (and `prefix_accounting_complete`) equal to the configured
     **truthful** value — `false` for A. It is not required true; a `true` there is a mismatch;
   - `launch.json` names the configured model birth; no `failure.json`;
   - both old births gone (same PID with different start ticks counts as gone and is
     never touched), waited for at most `current.settle_s`.

   A failing receipt, a native failure record, a lost process without a guard receipt,
   or a monitoring error stops and notifies. Exit 0, quiet, a limit or a stale
   result alone never passes. The controller replays nothing.
3. **Preflight** (≤ `preflight.timeout_s`, cap 900 s). Hash check → fresh selected-UUID
   `nvidia-smi` gate (memory below `gpu_idle_max_mib`, utilization 0; bounded wait
   `gpu_wait_limit_s`; no other device) → exclusive dispatch receipt → child. The
   command must contain `--checkpoint-only` and no `--restart-from`/`--legacy-wind2-evidence`.
   Then the declared `checkpoint_only.json` must show `physical_event_executed` false,
   cursor 0 / `wind_1`, time exactly `0x0.0p+0`, the successor lock hash and an
   `original` full-prefix epoch.
4. **Validation** (≤ `validation.timeout_s`, cap 300 s). Hash check → exclusive
   dispatch → child. The receipt (contract below) is hashed by the controller.
5. **B guard.** Hash check → validation receipt unchanged → fresh GPU gate →
   exclusive dispatch → the configured launcher/guard command. The controller never
   signals it. It notifies on guard start, on the first model `launch.json`, on a
   first observed hold/violation, and at the end.
6. **Verify B** after the guard process exits and is reaped: guard exit code 0;
   receipt as in step 2 plus `mode == "spawn"`, selected GPU UUID, the six original
   policy numbers (144000 s **per event**, CPU, RSS, device, log), four-event roster,
   supervisor birth equal to the controller's own child, `supervisor.config_sha256`
   equal to the pinned guard config; `launch.json` equal to the receipt's model and
   that birth gone; native result with `movie_history_complete`, successor lock/input
   hashes, profile, scenario kind, `plants` false, `covers_full_prefix` true with epoch 0,
   and the validated initial holder digest; pinned hashes still unchanged. Only then
   `successor_complete_LOCAL_ONLY.json` is written and the movies/comparison follow-up
   is queued, carrying the "do not run the old comparison directly" instructions.
   The controller runs no comparison or movie.

Bounds and endings: B monitoring is `4 × 144000 + successor.overhead_s` (overhead cap
4 h). An expired observer exits 4, says so, and stops nothing. A termination signal
exits 5 after terminating only an owned preflight/validation child; a running B guard
is left alone. Exit codes: 0 verified complete, 2 stopped/failed, 3 arming refused,
4 observer expired, 5 cancelled.

Signals: the source contains no `SIGSTOP`/`SIGCONT`/`os.kill`. The only `os.killpg`
is in `stop_owned_child`, guarded to the `preflight`/`validation` labels and a birth
check. The telemetry and queue helpers are killed only through their own `Popen`.

Receipts in `task_dir`: `armed_`, `state_`, `transitions_…jsonl`, `current_accepted_`,
`dispatch_{preflight,validation,successor_guard}_`, `child_{…}_` (PID, start ticks,
exit code, reaped, stop reason, output sizes), `{label}.stdout/.stderr_LOCAL_ONLY.log`,
`notification_NN_<kind>_{alert,receipt}_…`, `successor_complete_`, `terminal_`.
State/journal/alert writes are best effort and never suppress a notification;
dispatch and acceptance receipts are mandatory (unwritable → no dispatch).

Notifications use exactly `codex queue --thread UUID --message TEXT --resume`,
45 s timeout, up to three attempts on a failed queue, no retry after a timeout.
Receipts record `delivery_verified: false`; no delivery is claimed.

## Proposed config schema (illustrative template, SOURCE ONLY — every value is a placeholder)

Keys are exact; unknown or missing keys refuse.

```json
{
  "schema": "masy.serial_successor.config.v1",
  "task_dir": "/ABS/PARENT_TASK/controller_run_01",
  "thread_id": "00000000-0000-0000-0000-000000000000",
  "codex": "/ABS/PATH/TO/codex",
  "nvidia_smi": "/usr/lib/wsl/lib/nvidia-smi",
  "gpu_uuid": "GPU-<the selected physical GPU1 uuid>",
  "gpu_idle_max_mib": 64,
  "gpu_wait_limit_s": 3600,
  "poll_s": 30,
  "event_ids": ["wind_1", "water_1", "wind_2", "water_2"],
  "source_sha256": {
    "/ABS/.../queue_author/serial_controller.py": "<sha256>",
    "/ABS/.../supervisor.py": "<sha256>",
    "/ABS/.../b_guard_config.json": "<sha256>",
    "/ABS/.../b_launcher.py": "<sha256>",
    "/ABS/.../validate_initial_holder.py": "<sha256>",
    "/ABS/.../tools/masy_triplet.py": "<sha256>",
    "/ABS/.../current_lock.json": "<sha256>",
    "/ABS/.../inputs_v2/input_manifest.json": "<sha256>"
  },
  "current": {
    "guard": {"pid": 0, "start_ticks": "<decimal>"},
    "model": {"pid": 0, "start_ticks": "<decimal>"},
    "run_dir": "/ABS/.../water2_from_wind2_01_LOCAL_ONLY",
    "guard_exit_path": "/ABS/.../water2_guard_exit_LOCAL_ONLY.json",
    "guard_event_ids": ["water_2"],
    "source_lock_sha256": "<old A lock sha256>",
    "input_manifest_sha256": "<old A input sha256>",
    "covers_full_prefix": false,
    "initial_full_holder_digest_sha256": "<original A digest, or null>",
    "wait_limit_s": 172800,
    "settle_s": 90
  },
  "preflight": {
    "command": ["/ABS/python", "-I", "-B", "/ABS/.../tools/masy_triplet.py", "run-current-paired",
                "--lock", "...", "--lock-sha256", "...", "--inputs", "...", "--inputs-sha256", "...",
                "--output", "/ABS/NEW_PREFLIGHT_OUTPUT", "--run-dir", "/ABS/PREFLIGHT_RUN_DIR",
                "--checkpoint-only"],
    "cwd": "/ABS/...",
    "environment": {"PATH": "/ABS/venv/bin:/usr/bin:/bin", "HOME": "/ABS/..."},
    "timeout_s": 900,
    "checkpoint_only_path": "/ABS/NEW_PREFLIGHT_OUTPUT/checkpoint_only.json"
  },
  "validation": {
    "command": ["/ABS/python", "-I", "-B", "/ABS/.../validate_initial_holder.py",
                "--checkpoint-only-sha256", "{checkpoint_only_sha256}", "--receipt", "/ABS/.../validation_receipt.json"],
    "cwd": "/ABS/...",
    "environment": {"PATH": "/usr/bin:/bin"},
    "timeout_s": 300,
    "receipt_path": "/ABS/.../validation_receipt.json"
  },
  "successor": {
    "command": ["/ABS/python", "-B", "/ABS/.../b_launcher.py", "--validation-receipt", "{validation_receipt}",
                "--validation-sha256", "{validation_receipt_sha256}"],
    "cwd": "/ABS/...",
    "environment": {"PATH": "/usr/bin:/bin"},
    "run_dir": "/ABS/.../null_water_null_water_01_LOCAL_ONLY",
    "guard_config_path": "/ABS/.../b_guard_config.json",
    "guard_state_path": "/ABS/.../b_guard_state_LOCAL_ONLY.json",
    "guard_exit_path": "/ABS/.../b_guard_exit_LOCAL_ONLY.json",
    "source_lock_path": "/ABS/.../current_lock.json",
    "input_manifest_path": "/ABS/.../inputs_v2/input_manifest.json",
    "source_lock_sha256": "<new current lock sha256>",
    "input_manifest_sha256": "<new v2 input sha256>",
    "runner_profile": "masy.paired_terrain_runner.current_20261203.cuda.v1",
    "scenario_kind": "<the runner's scenario_kind string for the null scenario>",
    "overhead_s": 7200,
    "launch_confirm_s": 900
  }
}
```

Config rules worth knowing before writing it:

- All paths canonical absolute. `task_dir` must exist, be owned by the user and not
  group/other-writable. Preflight/validation/B output paths must not exist at arming.
- `source_sha256` must pin this controller, `guard_config_path`, `source_lock_path`,
  `input_manifest_path`, and every absolute `*.py` argument of the three commands.
  The config file is added automatically with the command-line hash. Files are read
  with `O_NOFOLLOW`, ≤ 16 MiB.
- Children get **only** the declared `environment` plus `CUDA_VISIBLE_DEVICES=<gpu_uuid>`;
  a different device in the config refuses. Nothing is inherited from the controller's
  environment, so declare `PATH`/`HOME` as needed.
- Command tokens: validation `{checkpoint_only_sha256}`; successor additionally
  `{validation_receipt}` and `{validation_receipt_sha256}`. Any other `{name}` refuses.
- `successor.source_lock_sha256` must differ from `current.source_lock_sha256`.

## Validation receipt contract (Codex's helper must write exactly this at `validation.receipt_path`)

```json
{
  "schema": "masy.null_successor.validation.v1",
  "accepted": true,
  "physical_event_executed": false,
  "next_event_index": 0,
  "next_event": "wind_1",
  "time_s_hex": "0x0.0p+0",
  "initial_full_holder_digest_bitwise_equal": true,
  "initial_full_holder_digest_sha256": "<B digest>",
  "original_initial_full_holder_digest_sha256": "<A digest, equal>",
  "soil_config_equal": true,
  "domain_equal": true,
  "forcing_equal": true,
  "source_lock_sha256": "<successor.source_lock_sha256>",
  "input_manifest_sha256": "<successor.input_manifest_sha256>",
  "runner_profile": "<successor.runner_profile>",
  "checkpoint_only_sha256": "<the {checkpoint_only_sha256} it was given>"
}
```

Extra keys are allowed. The file must be new (written by this dispatch) and should
be written atomically. The controller loads no arrays and does not recompute any digest.

## Requirements on Root/Codex's side

- **The B launcher must `exec` the supervisor** (same PID). Completion requires the
  guard receipt's supervisor birth to equal the controller's own child. A launcher
  that forks and waits would make a genuinely complete B report as
  `successor_failed_or_incomplete` (run unaffected, report wrong).
- The supervisor config must place the model output at `{run}/model` (the reference
  supervisor already reads `run_dir/model/result.json`), and `run_dir`, guard state
  and guard exit paths must match the controller config.
- The null physics (2 h zero wind as 12×10 min alternating SE/SW, 600 s at 360 mm/h
  rain plus recession, no plants) lives entirely in Root's inputs and guard config. The
  controller checks identity hashes, profile, scenario kind and `plants: false`; it
  cannot and does not inspect forcing.
- Retaining a recoverable boundary on B failure is the guard/runner's behaviour
  (hold in memory, `last_checkpoint.json`). The controller deletes nothing and
  records whether that file exists.

## Questions and limitations

1. **Lock/input file hash vs identity hash.** The controller requires
   `source_lock_path` and `input_manifest_path` to be pinned but does not assert that
   their file hash equals `source_lock_sha256` / `input_manifest_sha256`, because I
   could not confirm from the references that `--inputs-sha256` is the manifest file's
   hash. If both are plain file hashes, say so and I'd add the equality check.
2. **A's initial holder digest.** `current.initial_full_holder_digest_sha256` may be
   `null`. If set, A's `result.initial_full_holder_digest.sha256` must equal it; I did
   not confirm that A's recovery result carries that field in this shape. With `null`,
   original-vs-B equality rests on the validation helper alone.
3. **A's accepted `event_type`.** The gate requires `event_type` on all four of A's
   accepted events (restored prefix included). Check one real restored record.
4. **No resume.** After any dispatch or terminal receipt the task directory cannot be
   re-armed. If the controller dies while B runs, B and its guard continue, but the
   end-of-B verification and notifications will not happen; Root must verify by hand.
   Re-arming with a new `task_dir` before B was dispatched is possible; the supervisor's
   own exclusive `run_dir`/state checks are what stop a second B across task directories.
5. **Cancellation/expiry during B** leaves the guard running without a parent. That
   is intended (the guard owns B), but its exit code is then unobserved.
6. **GPU idle gate** is the reference one (memory and utilization of the selected
   UUID). It does not list compute processes, and there is an unavoidable short window
   between the gate and the child's first allocation; the supervisor repeats the gate
   itself before launching the model.
7. **Owned-child stop** signals the child's process group. A preflight worker that
   moves itself to another session would survive a timeout; the next GPU gate would
   then see the device busy and refuse.
8. **Hold notification is once only** (first hold/violation seen in the guard state),
   and only after `launch.json` exists. The controller keeps watching afterwards.
9. `gpu_uuid` is validated by format only; there is no built-in allowlist, so Root's
   config is the sole statement of which device is GPU1.
10. Tests execute the fake `nvidia-smi`/`codex` scripts from a temp directory via a
    shebang; a `noexec` temp mount would fail those tests for an unrelated reason.

## Test coverage (unexecuted)

`python -B -m unittest -v test_serial_controller` from this directory. Covers: the
pure A/B guard and native gates including truthful `covers_full_prefix=false`, PID
reuse and exit-0-alone; checkpoint-only and validation gates; config strictness and
bounds; external config hash; full serial order with device pin and verified
completion; exactly-once (re-arm and held lease); failed A, native-result mismatch,
native failure record, stale result without guard receipt, honest expiry, births still
present, cancellation — each with no dispatch and foreign births left alive; busy and
unreadable GPU; preflight failure, executed-event record and timeout; validator
refusal, missing receipt and unequal holder; source change before arming and between
dispatches; pre-existing B output; B failure, B launcher refusal; unavailable queue
helper not changing the outcome; and a source check that no model/foreign signal path
exists. Not covered: the B hold notification, B observer expiry, cancellation while a
guard is running, and the `--check-only` CLI path.
