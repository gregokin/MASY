# Independent task-control source review

Disposition: **ACCEPT after the two verifier corrections below.** No remaining confirmed high/medium control blocker found in the reviewed source. This was a read-only source review; I ran no tests, model, GPU query, process control or Git action and read no saved model/forcing/terrain payloads. Root reported two corrective CPU gate tests passing; I inspected their source without executing them.

## Findings and disposition

1. **MEDIUM — preflight verifier imported from an unauthenticated lock prefix. FIXED.** The original `verify_preflight.py` read the prepared lock and inserted `lock['sys_path_prefix']` before checking its external SHA or invoking the owning runtime verifier. This could produce a purported independent proof using unvalidated import roots; production's later verifier still failed closed. Current `verify_preflight.py:35–45` checks the external lock SHA, uses `launch_bound_case.load_pinned_runtime` and calls `runtime.verify` before the sealed prefix/Maple import. `tests/test_verify_preflight.py:17–30` checks a tampered lock cannot reach the project-import helper.

2. **MEDIUM — qualification success omitted the termination/status gate. FIXED.** Child code0 and `reaped=True` alone did not reject a cancelled/limited finite check whose child happened to exit0 during cleanup. Current `require_closed_launch` (`verify_preflight.py:27–31`) requires status closed, plain integer0, genuine wait and an explicitly present null termination reason; it is called for both full initial and cold restore (`:65–67`). `tests/test_verify_preflight.py:32–43` covers running, bool/nonzero exit, missing wait, cancellation/limit and missing termination reason. Root reported both gate tests PASS0.006s. No actual qualification receipt was examined by this reviewer.

## Confirmed control contracts

- `control/spawn_guard.py:12–34` hash-authenticates the accepted fresh-spawn source and its nested pinned vendor sources, then changes only that freshly executed private vendor module's event tuple to `wind_1, water_1, wind_2`. The Config/reading classes and supervisor methods use the same vendor instance; existing processes/modules are not attached or changed.
- The guard uses fresh direct Popen ownership and the accepted finalization/wait path. The actual model remains the same child when `launch_bound_case.py:101` execs the sealed bootstrap. The adapter admits only the new task's canonical paths, exact launcher argv/entrypoint, GPU0 UUID, environment and unchanged limits (`control/spawn_guard.py:47–69`). The fixed device is `GPU-5c8bd3d4-2885-82c6-a0f0-ad2b7f87b871`; policy remains40h per event, requested CPU576000/576010s, RSS6GiB, driver11136MiB and logs4MiB. There is no GPU1 transport/control target.
- Inherited telemetry tolerates isolated failures and holds at3consecutive failures or30s outage; actual healthy samples and all fresh guards/identity checks are needed before telemetry CONT. Native `failure.json` makes a sticky hold and also blocks success at natural exit. Real resource/source/error/cancellation holds do not become telemetry recovery. The pre-existing CPU administrative-limit-repair path remains guarded by the original requested cap: raising a kernel value cannot waive the requested aggregate CPU budget.
- `launch_production.py:29–38` requires pinned source/control acceptance and fresh output/state, rechecks selected-device idleness, and launches only the detached owning guard. The vendor checks GPU admission again before model Popen. Existing claim/state/run artifacts prevent automatic retry. Production must use the reviewed dispatcher; guard's internal CLI validates fixed scope/hashes, while the dispatcher owns the acceptance-boolean gate.
- `launch_bound_case.py:13–41` validates the full immutable MASY object before importing its verifier. Its initial checkpoint/lock/input/proof identities are hash-bound and cross-checked (`:69–84`); public `bootstrap_spec` and the actual exec environment require GPU0 (`:89–101`). It starts only from the accepted clock-zero checkpoint and never selects a live/failed case state. Native cold restart still performs its own exact policy/source/physical validation.
- `observer/watch.py:33–46` derives lock and full input-manifest SHA from the exact new-task prepared references and checks both current files. The accepted watcher then requires an externally hashed watch config, the new case/profile/three events/device, exact guard/model births and guard-config SHA. The lock/input bindings are captured for this watch; changes cannot retarget a live watcher.
- Observer completion requires native full completion/movie history and exact profile/source/input/events, successful fresh `supervisor_popen_wait`, unchanged policy/source, and actual absence of both bound births, including zombies. Publication races are reread before declaring a missing guard. Native failure is inspected first; a telemetry pause remains under its guard. Strict finite bounded metadata, directory singleton/claim, fallback callback persistence and one terminal callback are retained.
- Callback code only queues the existing authorized thread. It requests independent verification, movies/export/loss reporting after all3events and explicitly forbids another model dispatch or affecting GPU1 (`observer/watch.py:49–63`). Failure notifications forbid resume/restart/control changes. No observer model/GPU/signal/restart function exists.
- Finite `launch_native_check.py` supports only verify/short/restart/initial preflight/initial cold restore, uses the same pinned runtime/public bootstrap, checks final GPU environment, and applies bounded private child/session limits. Its cancellation/error cleanup targets only its own new finite-check group and genuinely waits (`:96–153`). It cannot dispatch the full production schedule. Preflight restore includes `--checkpoint-only`.

## Test coverage inspected

The guard tests use private birth-authenticated CPU dummy children and explicit fixture overrides: same-PID STOP/CONT twice, pause-clock exclusion, direct-child Popen wait, idle admission refusal, sticky/final-probe/CPU_PENDING/native-failure/identity cases, three-event scope and startup/final-failure regressions. Observer tests use synthetic metadata and mocked process/queue calls: three-event/profile/pin/birth/limits/reaping checks, failure-before-process checks, pause handling, exit-publication race, strict nonfinite metadata, one-shot callback and storage/timeout failures. Actual native science, GPU qualification and run success remain separate Root work.

## Exact reviewed sources

| Source | SHA-256 |
|---|---|
| `control/spawn_guard.py` | `fa043b1897c68980e33b8f41a31016e0faf35b713b6e231d3427fef9f2e37af1` |
| `observer/watch.py` | `e70171751376b9f58bbb3272eccebea4aedc4a1cdd52c56ae4bf56559f4143e7` |
| `launch_production.py` | `3fd74fd913e6a29bef7bd2e3972c74d54dbd4abe7258eb5a98327f61ceedfcb6` |
| `launch_bound_case.py` | `d29728c61bd1d5204af31d0f50febf3284d1d70a82f0580afbef96ca5a21333b` |
| `launch_native_check.py` | `e5b3ba93582625d2214d094667814812e0d7ad6e4a40bd5783fada4474b8508d` |
| corrected `verify_preflight.py` | `8a6272a62fa466f48118fe15b29949f97e12427fe80a78e0dc0f88f87345ced2` |

Pinned base source hashes independently checked: fresh-spawn guard `9ef3561a…`, fresh-spawn observer `06f1c6e6…`, telemetry recovery `b1447008…`, original per-event vendor `aeed998f…`. Hashes match the constants actually read by the new adapters. No implementation file was edited by this review; only this report was written.
