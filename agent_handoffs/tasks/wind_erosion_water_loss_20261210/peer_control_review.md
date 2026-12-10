# Independent task-control source review

Final source-control disposition: **ACCEPT after all six findings below were corrected and source-confirmed.** No remaining confirmed high/medium control or verifier-API blocker. This was a read-only source review; I ran no tests, model, GPU query or process-control action and read no saved model/forcing/terrain payloads. Root reported corrective CPU gate tests passing; I inspected their source without executing them. No Git mutation or implementation edit was made by this review. Actual short/restart/full qualification and production success remain separate Root evidence, not established by this source acceptance.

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

## Initial reviewed source set

| Source | SHA-256 |
|---|---|
| `control/spawn_guard.py` | `fa043b1897c68980e33b8f41a31016e0faf35b713b6e231d3427fef9f2e37af1` |
| `observer/watch.py` | `e70171751376b9f58bbb3272eccebea4aedc4a1cdd52c56ae4bf56559f4143e7` |
| `launch_production.py` | `3fd74fd913e6a29bef7bd2e3972c74d54dbd4abe7258eb5a98327f61ceedfcb6` |
| `launch_bound_case.py` | `d29728c61bd1d5204af31d0f50febf3284d1d70a82f0580afbef96ca5a21333b` |
| `launch_native_check.py` | `e5b3ba93582625d2214d094667814812e0d7ad6e4a40bd5783fada4474b8508d` |
| corrected `verify_preflight.py` | `8a6272a62fa466f48118fe15b29949f97e12427fe80a78e0dc0f88f87345ced2` |

Pinned base source hashes independently checked: fresh-spawn guard `9ef3561a…`, fresh-spawn observer `06f1c6e6…`, telemetry recovery `b1447008…`, original per-event vendor `aeed998f…`. Hashes match the constants actually read by the new adapters. No implementation file was edited by this review; only this report was written.

## Supplemental production/short-proof review

The strengthened `launch_production.qualification` now requires pinned full/short records with `verified is True`, both lock identities matching the actual production lock, full-input SHA and initial-checkpoint ref matching the production spec, exact spec→preflight path/hash, and accepted MASY/SYRUP commits equal to the actual lock (`launch_production.py:25–47`, source SHA `7505881ee2f23a5d6685ace07cb4f7e5a835bd278411e4490cb26621e9d90b58`). That binding is sound, conditional on truthful short-verifier evidence. The two synthetic proof-binding tests were inspected, not executed by me.

Three confirmed MEDIUM gaps in the initial `verify_short.py` (SHA `c30ea543c2a4800afffc086aff760e07c65b8d0a239544fa43f129d0cd555924`) were corrected before its proof could qualify production:

3. **Stale evidence is relabelled with the current source lock. FIXED.** Initial verifier did not bind either native result/launch to prepared lock/short-input/profile, then put the current prepared SHA into its proof. Current source authenticates lock and short-input manifest, binds both launches' lock/device/roles and both results' source/input/profile (`verify_short.py:32–60`), and records the bound input SHA.

4. **Nonfinite ledger values can evade the closure predicate. FIXED.** Initial plain JSON parsing admitted NaN/Infinity, allowing nonfinite closure comparisons to evade rejection. Current strict parser refuses constants/exponent overflow (`verify_short.py:21–28`); ledger values must be numeric/finite and bounds nonnegative (`:62–70`). Native tolerances remain unchanged.

5. **An empty matching array set is accepted. FIXED.** Initial loop only compared keys/counts. Current source calls the actual native host-only `read_accepted_boundary_manifest`, requires its49array count and file hashes/sizes, compares NPZ rosters to the native tables and requires all49arrays compared (`verify_short.py:72–102`). I inspected the actual native API signature and table structure; this API validates manifest identity/seal/source/kernel/closed schema and array tables without GPU access. Source reviewed at this stage: `325333427b91b284512d8babf2eaf21b478b7b527217f623aba929b2186650ba`.

6. **MEDIUM — raw packed restart envelope is used as decoded data. FIXED.** `paired_restart._pack` encodes every float as a `{"float_hex":...}` object. The intermediate short verifier passed this packed identity to the native manifest reader; preflight compared a packed loss-state object to numeric0.0. Both now call sealed `masy.paired_restart.read_restart` with the exact checkpoint reference SHA before inspecting the decoded state or invoking the native reader (`verify_short.py:73–84`; `verify_preflight.py:75–96`). Returned native-directory references are also compared to the intended directories. This authenticates the wrapper scalar/receipt link without changing any scalar codec, native format or physical state.

These findings concern proof integrity/API compatibility, not a claim that an actual run produced bad data. No actual model/checkpoint/result payload was read by this reviewer. The final full preflight verifier also authenticates native manifests/file hashes and requires the49array comparison. The finite launcher now includes a preserve-mode short check through the same fixed new entrypoint/device/private-child limits; it still cannot dispatch production or target GPU1. That bounded addition was independently read in source, not executed by this reviewer.

## Final accepted source hashes

| Source | SHA-256 |
|---|---|
| `control/spawn_guard.py` | `fa043b1897c68980e33b8f41a31016e0faf35b713b6e231d3427fef9f2e37af1` |
| `observer/watch.py` | `e70171751376b9f58bbb3272eccebea4aedc4a1cdd52c56ae4bf56559f4143e7` |
| strengthened `launch_production.py` | `7505881ee2f23a5d6685ace07cb4f7e5a835bd278411e4490cb26621e9d90b58` |
| `launch_bound_case.py` | `d29728c61bd1d5204af31d0f50febf3284d1d70a82f0580afbef96ca5a21333b` |
| finite `launch_native_check.py` | `02d4bc2bbe0fe8192413f8265e6c52738829eb948115b306355cc8c82c30077d` |
| corrected `verify_preflight.py` | `59c16342bc176d7389b2577b2709e969b9d12c4e194435b6ab04f69244f3fb3b` |
| corrected `verify_short.py` | `309cab9ddda90a2e84e445adf311468e8470367148f3c12cb98d851601d6b57e` |

Root must retain actual source/input/launch/wait/qualification receipts and require the genuine qualification results before the new production gate. This source review supplies no placeholder physical pass and authorizes no additional model action.

## Final preparation, preserve-proof and watch-launch review

**ACCEPT for the bounded task-only source changes below; no confirmed remaining high/medium blocker.** I independently read all four frozen helpers. `launch_production.py` remains byte-identical to the strengthened R2 source accepted above. No model/GPU/process action, test execution or actual result/checkpoint/terrain/forcing payload access was performed for this follow-up. Root's reported physical qualification remains separate evidence.

- `prepare_production.py:24–38` requires all three independently produced proofs to be verified, authenticates the prepared lock and binds short/full/preserve evidence to that source pair and the full proof to the selected full input. Its spec carries the full proof's actual initial-checkpoint reference (`:39–46`). The final configuration pins source/control acceptance, proof files, lock, manifest, checkpoint envelope and this review, and passes the unchanged guard's scope validator without spawning (`:47–74`). Exclusive output creation refuses an existing preparation; this is not a retry/migration tool.
- `verify_preserve.py:20–29` authenticates the new runtime before sealed project imports, and `:30–53` binds each completed old/new run to its explicit source and input identity plus an authenticated decoded restart envelope. The old native checkpoint is checked against its original sealed envelope and payload hashes without treating it as a new-source restart; the new checkpoint also passes the owning native manifest reader (`:54–65`). The verifier compares all49 physical holders byte-for-byte, eight native metadata groups and native water receipts, while refusing an added native loss ledger/receipt on the preserve path (`:66–86`). This proves the checked case's default-path parity; it is not a generic upstream migration qualification.
- `verify_preserve.py:17–19` now sets `NUMBA_CACHE_DIR` to the task-owned `preserve_proof_cache_LOCAL_ONLY/numba` before the sealed native imports. This resolves the reported runtime cache-location error without changing core source, physical state, source locks or numerical controls. The short/full verifier cache changes have the same run-owned purpose.
- `launch_watch.py:20–40` binds the watcher source to the guard-config pin, waits for the exact configured guard/model ownership metadata, then checks both live birth identities and the model's direct parent relation. It passes the exact config hash, source/input identities, new profile/device/event roster and authorized callback thread into the already reviewed read-only observer (`:41–57`). Its exclusive config/log files prevent duplicate dispatch in this task; only the observer is spawned (`:58–65`). It has no model/guard signal, restart, resume or successor dispatch path. Completion and failure remain the observer's independently checked evidence gates, not this launch receipt.

| Final helper | SHA-256 |
|---|---|
| `prepare_production.py` | `6e5d8ace1e0dc7142c70ab118445b237084e43d4b8cfb212e9f165300dc1778e` |
| `launch_watch.py` | `6d1b288787ac4981a53d6e5e14745ee40bbef8f5aacce88bbaceabdd34682113` |
| `verify_preserve.py` | `7851d9b12fe01bca4e8dddab4d5e51c44f44b4239563740b8115137fd1568ca1` |
| unchanged `launch_production.py` R2 | `7505881ee2f23a5d6685ace07cb4f7e5a835bd278411e4490cb26621e9d90b58` |

The preparation's acceptance record is a local orchestration gate, not independent evidence by itself. Root must use the actual successful qualification receipts and retain genuine launch/wait records. This follow-up reviewed source only and makes no production-completion claim.
