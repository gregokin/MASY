# Per-event supervision policy (`supervisor.py`)

The author supplied source only. Codex corrected the independent review findings
and ran ten CPU dummy-process tests successfully (29.739 s). Nine regression
checks and six queue checks also passed. Final source review and live shadow
qualification are recorded separately; this file does not assert a live takeover.

## What changes and what does not

Only supervision changes. The allowance is **144000 s (40 h) of wall time for
each of the four scheduled events** (`wind_1`, `water_1`, `wind_2`, `water_2`),
not for the whole scenario. The native model keeps its PID, address space, GPU
context, physics, inputs and source. The supervisor:

- never restarts, checkpoints, reconstructs, injects memory into, or attaches a
  debugger to the model;
- never writes inside the run directory in attach mode (no model progress,
  history, input, or old controller/helper file is touched);
- reads only process metadata, small JSON metadata and file `stat`; it never
  opens an NPZ/array payload;
- sends only `SIGSTOP` and `SIGCONT` to the model or original controller.
  `Supervisor._signal` rejects other signals for those targets. A timed-out
  telemetry helper alone may be killed during bounded cleanup;
- changes no numerical tolerance, step/CFL/physical guard, or source guard.
  Native guards may still fail honestly.

## CLI

    python -B supervisor.py --mode attach|spawn --config <JSON>

Standard library only. Exit code `0` = verified success, `2` = owned but
incomplete/held/failed, `3` = refused or never owned (nothing signalled, or only
shadow observation).

The production CLI uses the verified absolute WSL path to the real selected-UUID
`nvidia-smi` query (10 s plus 2 s bounded cleanup). One uninterruptible helper
is retained and nonblockingly polled; no repeated probe is spawned while it remains. No config key can disable or replace it: unknown keys are
refused, and a fake reading can only be injected through the Python-level
`FixtureOverrides` object, which only admits `FIXTURE-…` device names and
shortened timings and cannot be expressed in JSON.

## Configuration (every key required, no others accepted)

Common:

| key | value |
|---|---|
| `schema` | `masy.per_event_supervision.config.v1` |
| `mode` | `attach` or `spawn`, equal to `--mode` |
| `run_dir` | canonical absolute path supplied by Root (attach: existing; spawn: new, parent exists). Never inferred from the script location |
| `event_ids` | exactly `["wind_1","water_1","wind_2","water_2"]` |
| `event_wall_s` | `144000` |
| `aggregate_cpu_soft_s` / `aggregate_cpu_hard_s` | `576000` / `576010` |
| `gpu_uuid` | one of the two UUIDs the old controller admits |
| `rss_limit_bytes` | `6442450944` (6 GiB) |
| `driver_device_limit_mib` | `11136` |
| `per_log_limit_bytes` | `4194304` (4 MiB) |
| `expected_sha256` | `{canonical path: sha256}`, 1..64 files of at most 4 MiB each; must include `supervisor.py` itself. Add any control/source file that must not change |
| `expected_model_entry` | Attach: actual native command-line substring. Spawn: frozen command-entry substring; this run uses `launch_locked_pair.py`, whose pinned source execs the sealed native entry in the same PID. |
| `state_path`, `exit_path` | new files outside `run_dir`, in an own directory not writable by group/other |

Attach only: `model_pid`, `model_start_ticks`, `old_parent_pid`,
`old_parent_start_ticks` (start ticks as decimal strings), `arm_path`.

Spawn only: `command` (string array from the existing selected descriptor,
containing `{run}`; first element on the old interpreter allowlist) and
`environment` (explicit string dictionary, may be `{}`).

`arm_path` is not a spawn key. The config file's own hash is taken at load and
then guarded like every other expected file. In production the directory holding
`supervisor.py` must also be private (own, not group/other-writable).

Other retained gates are constants, not config: file 2 GiB, fd 2048, core 0,
CPU margin 600 s, GPU idle gate `< 64 MiB` and `0 %` (spawn), free disk
`>= 8 GiB` (spawn), poll `<= 1 s`, GPU probe every 2 s, source rehash every 30 s.

## Reusable pure pieces

`parse_proc_stat`, `model_identity_mismatches`, `cpu_decision`, `validate_arm`,
`parse_gpu_csv`, `parse_progress`, `parse_history_index`,
`boundary_frame_names`, `EventClock`, `RunMetadata`, `build_config`.
`Supervisor(config, gpu_probe=…)` is the injection point; it refuses any probe
other than `nvidia_smi_probe` for a production configuration.

## Attach mode

**Shadow (read-only).** Authenticates on every tick: model PID + start ticks,
model PPID equal to the old parent PID with its start ticks, `PGID == SID ==
model PID`, the expected entry in `/proc/<pid>/cmdline`, same user, and that the
original `launch.json` names this PID/start/GPU. It refuses if the original
`exit.json` already exists or a file of the original source receipt changed.
Any identity mismatch ends the supervisor with status `refused` and zero
signals. Shadow publishes `shadow.ready`, `shadow.blockers` and the exact
`shadow.arm_template`. A stop signal to a shadow supervisor just ends it: the
original supervisor still owns the model.

Readiness requires a healthy device reading, RSS/log within limits, unchanged
sources, the retained file/fd/core limits on the model, a running old parent,
and a resolved event clock. Two conditions do **not** block readiness, because
taking over is what preserves the model; they are listed under
`post_handoff_immediate_pause_reasons` and cause an immediate pause after
handoff: the CPU margin under the old kernel limit, and an already-exceeded
per-event allowance.

**Arming.** Root creates `arm_path` containing exactly the template:

    {"schema": "masy.per_event_supervision.arm.v1", "allow_handoff": true,
     "run_dir": …, "gpu_uuid": …, "model_pid": …, "model_start_ticks": …,
     "old_parent_pid": …, "old_parent_start_ticks": …,
     "supervisor_pid": …, "supervisor_start_ticks": …}

Any differing field, extra key or partial write leaves the supervisor in shadow
with `arm_problems` published and nothing signalled. The supervisor identity is
part of the arm document so a stale arm file cannot arm a different instance.

**Handoff.** When ready and armed, every identity is re-read, then `SIGSTOP` is
sent to the old parent PID only. The supervisor waits for the parent to show
state `T`, records the handoff, and becomes owner. The model is not signalled.
The stopped parent stays alive because it owns the `Popen` and the reaping. If
the parent is later found running while the model is alive it is stopped again
and the incident is recorded. The separate old coordinator is never touched.

**Root must arm before the old 40 h whole-run wall limit of the old parent
expires**, and must deal with the old coordinator separately.

## Per-event clock

- Authority for what is accepted: `model/progress.json` `accepted_events`,
  which must be an ordered prefix of the four events and may never shrink.
- Event 0 starts at the original `launch.json` `utc_start` (setup included,
  conservatively).
- Event i > 0 starts at the mtime of the frame that the history index lists with
  `phase == "boundary"` for the **accepted** event i-1. Not takeover time, not an
  evolve call, not a movie frame. Rain and every recession inside `water_1` are
  charged to `water_1`.
- Only complete lines of `model/surface_history_LOCAL_ONLY/index.jsonl` are
  parsed; the frame file is `lstat`ed, never opened.
- A start is latched once. A partial JSON, an append race, a rollback, a
  non-prefix or a missing frame retains the previous clock and is flagged; no
  start or deadline is invented. If an event is accepted but its boundary frame
  cannot be located, the earlier start keeps being charged (`resolved: false`).
- Elapsed time at reconstruction is `now - start` on the wall clock (so
  observation lag from the real boundary mtime is charged and reported), then
  advances on the monotonic clock.
- With four accepted events, finalization stays charged to `water_2` until the
  process exits.
- Pauses issued by this supervisor are journaled and excluded from active
  elapsed time. The model's own clock is never altered.
- State and receipt report, per event: start, boundary mtime, wall interval,
  excluded pause seconds, active seconds, and whether the start was observed
  live or reconstructed.

## Guards: pause, never kill

When owner, any of these sends `SIGSTOP` to the authenticated model process
group (`PGID == SID == model PID`, start ticks, parent, user re-checked
immediately before the signal), publishes the reason, and keeps the supervisor
alive as holder:

`event_wall_limit`, `polled_rss_limit`, `driver_device_limit`,
`device_monitor_unavailable`, `log_limit`, `source_changed`,
`monitor_exception` (any telemetry or supervisor exception),
`aggregate_cpu_limit`, `old_parent_lost`, `supervisor_SIGTERM|SIGHUP|SIGINT`,
and `cpu_admin_adjustment_pending`.

A held model is reported `complete: false`; it is never a success. If the model
cannot be authenticated, nothing is signalled and `hold_error` is published.
A held model found running again is re-stopped (no unauthorized extension).

**CPU.** Every tick reads the real `prlimit(RLIMIT_CPU)` of the model and its
total `utime + stime`. If `min(kernel soft, kernel hard, 576000) - used <= 600 s`
the model is paused before `SIGXCPU` can destroy state. While the kernel limits
are below the requested aggregate the reason is `cpu_admin_adjustment_pending`.

**The only automatic resume:** a pause whose sole reason is
`cpu_admin_adjustment_pending` is continued (`SIGCONT` to the same group) once
the kernel reports soft `>= 576000` and hard `>= 576010`, more than 600 s
remain, a fresh device and source check pass, and no other violation, hold
error, stop signal or parent loss exists. Every other pause is kept for a future
explicit user instruction. The supervisor never raises a limit itself.

**Signals to the supervisor.** An owner pauses the model and stays alive as
holder. No `finally` path terminates anything.

## Completion and reaping

Attach: the old parent stays stopped while the model is alive. Only after the
model is seen, on two consecutive polls, as a zombie with no remaining thread
(or absent) with the expected PID/start, the supervisor sends `SIGCONT` to that
exact parent. It may first record an obsolete limit if stopped mid-loop; its own `wait` then reaps the
child and writes the genuine `exit.json`. The supervisor waits up to 300 s for
that receipt (matching PID/start, `reaped: true`) and for the model process to
be gone. If the parent is missing or the receipt never appears, the receipt says
`reaping.verified: false` and success is false.

Spawn: the supervisor owns the `Popen`, reaps on natural exit, and writes
`launch.json`/`exit.json` in the run directory in the old layout (plus
`wall_policy: per_event`).

Success (`exit_path` receipt `success: true`, exit code 0) requires all of:
model exit code 0, native `model/result.json` with `complete`,
`physical_complete` and `movie_history_complete` all true, verified reaping, no
violation, no hold error, not held.

The receipt at `exit_path` is written once, exclusively, and contains the
effective policy, per-event timing, CPU limit history, peaks, pauses, the signal
journal, handoff record, own/model/parent identities, reaping facts and the old
source receipt with `unchanged`. Original `launch.json`/`exit.json` are never
written in attach mode. `state_path` is created exclusively, then replaced
atomically each tick; `state_path + ".journal.jsonl"` appends every signal,
pause, resume and handoff.

## Spawn mode

Same frozen model/input bootstrap, same command descriptor (`{run}` replaced),
interpreter allowlist, environment, GPU idle gate, exclusive new run directory
and caches, `stdout_LOCAL_ONLY.log`/`stderr_LOCAL_ONLY.log` capture, new
session, file 2 GiB / fd 2048 / core 0 as the old controller. `RLIMIT_CPU` is
`(576000, 576010)`. A failure after the fork pauses and holds; it never kills.

## CPU fixture tests (`cpu_fixture_tests.py`, Root runs)

    python -B cpu_fixture_tests.py

Dummy CPU subprocesses in a private temp directory, synthetic metadata, fake
device reading only through `FixtureOverrides`. Expected runtime roughly 40 to
60 s.

1. Old-style parent with a 5 s whole-run limit, child needing about 8 s in four
   events: arming stops only the parent, the same child PID keeps progressing
   and exits 0, the parent is resumed after the exit and genuinely reaps.
2. Start of the active event comes from the prior accepted boundary mtime and
   survives takeover, evolve updates, partial JSON, rollback, a missing frame
   and pauses (pure, no processes; also checked live in test 1).
3. Per-event expiry pauses the same child, counters and CPU time stop, PID
   remains; cleanup kills only the test's own authenticated dummy group.
4. CPU margin pause, no resume until the test really raises the soft limit
   within the dummy's existing hard cap, then automatic resume, same PID.
5. Four identity mismatches and two unmatched arm documents send no signal.
6. Spawn natural completion. 7. A stop request to an owning supervisor pauses
   and holds. 8. Production config/probe guards. 9. Pure decisions.
10. A failed driver probe pauses the existing dummy while its guard remains alive.

Nine independent regressions additionally verify bounded real and uninterruptible
probe cleanup, final source checks with positive completion control, completed
and final event allowances and unresolved final metadata. Six queue checks cover
serial gating, identity and publication/handler-readiness failures.

## Limitations and things Root must check

1. **Bounded verification.** The author executed nothing. Codex ran the nine CPU dummy-process tests and separate regressions successfully. Live shadow qualification and administrator CPU amendment have independent receipts; neither is implied by the toy checks.
2. **History index format is assumed.** `masy/sequential_movies.py` was not in
   the packet. The parser accepts `phase`/`event_id` at the top level or under
   `metadata`, and a frame filename under one of `file`, `filename`,
   `frame_file`, `frame`, `name`, `path`, relative to the history directory. If
   the real index differs, or frames are not one file each, the clock for events
   after the first cannot resolve: shadow then reports `ready: false` with
   `event clock unresolved` and no handoff is possible. Check a shadow run
   against the live index before arming.
3. **Old exit receipt may carry a stale reason.** If the old parent happened to
   be stopped outside its `child.wait`, on resume it can record
   `termination_reason: "wall_limit"` (or a controller exception from its
   interrupted `nvidia-smi` call) even though the model exited by itself with
   code 0. It cannot kill the model then, because the model has already exited.
   The supervision receipt reports this field verbatim as historical. The
   existing coordinator's `complete()` rejects any non-null reason, so the
   replacement coordinator should use the supervision receipt.
4. **The old controller's own source hash** is under the key `controller` in
   `launch.json` without a path, so it is only guarded if Root lists that file in
   `expected_sha256`.
5. **Supervisor death.** If the supervisor is killed with `SIGKILL` or the host
   stops, a running model continues unsupervised under the stopped parent, and
   pause exclusions exist only in the journal. A second supervisor cannot reuse
   the same `state_path`; re-attaching is not implemented.
6. **No explicit resume command.** A hold other than the CPU-pending one has no
   resume path here by design, and an external `SIGCONT` to a held model is
   countered with a new `SIGSTOP`.
7. **Kernel CPU limit.** Until the separately supplied administrator command
   raises it, the model will be paused about 600 CPU-seconds before 144000.
   A single telemetry failure (for example one failed `nvidia-smi` call) also
   pauses with no automatic resume, as specified.
8. **Parent stop is asynchronous.** Between the `SIGSTOP` and the confirmed `T`
   state (normally milliseconds) the old parent could still act; the supervisor
   reports `handoff_parent_stop_pending` until confirmed.
9. Frame mtimes rely on the run filesystem keeping sub-second timestamps and on
   the host wall clock not stepping between `utc_start` and the boundaries.


Codex corrections before live handoff: CPU margin protection acts before any blocking GPU query; completed event allowances remain enforced after prefix jumps; final stable metadata must resolve all four accepted events; final elapsed and source checks run before success. The old parent may resume mid-loop and preserve an obsolete postmortem wall_limit while genuinely reaping exit0. Its historical receipt is retained; the separate effective guard receipt governs queue completion.
