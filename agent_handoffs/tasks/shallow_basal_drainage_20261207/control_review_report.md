**Verdict: NOT ACCEPT.** I found five blocking defects, all small and local to the control scripts, with no physics or solver changes needed. This is a source-only read of the four packet files; nothing was run, and `triplet_current_terrain_runtime`, the guard and the `codex` CLI are outside the packet and were not inspected.

## Blocking defects

**B1 — HIGH — GPU pin is checked on the wrong environment (both launchers).**
- `launch_bound_case.py:32` checks `os.environ["CUDA_VISIBLE_DEVICES"] == UUID`, but `:60` builds the exec environment from `boot["env"]` and `:69` execs with that, discarding `os.environ`.
- Nothing asserts that the environment actually passed to the model contains the pin. If `bootstrap_spec` does not carry it through, the model sees every GPU, including GPU1.
- `launch_native_check.py:69-86` has the same gap and no `os.environ` check at all, yet `:76` records `physical_uuid=UUID` as if it were enforced.
- Fix: after the merge, require `env.get("CUDA_VISIBLE_DEVICES") == UUID` in both files, failing closed before the exec or `Popen`.

**B2 — HIGH — the preflight does not exercise the bootstrap that production uses, and the verifier is imported from an unverified tree.**
- `launch_native_check.py:20,39-40` imports the runtime from the mutable worktree `thin_bed_wtw_20261207/masy_worktree/src`. `launch_bound_case.py:51-53` imports it from the lock's object path. So short, restart and preflight qualify one module's `bootstrap_spec`, and production runs another's.
- The worktree's HEAD and cleanliness are never checked against `accepted["masy_commit"]`.
- In both files the import happens before `runtime.verify(...)`, so the verifier itself comes from the tree being verified.
- Neither launcher sets `sys.dont_write_bytecode`, so the import may write `__pycache__` into the tree if it is writable.
- Fix: have both launchers import from the same lock-pinned path, set `sys.dont_write_bytecode = True` before the import, and at minimum derive the native-check path from the lock rather than `M`.

**B3 — MEDIUM — race misreports a clean completion as `supervisor_missing` (`watch_run.py:36-60`).**
- The exit receipt is read at `:39`, and guard liveness is checked later at `:59`.
- If the guard writes its receipt and exits between those two points, the poll returns `supervisor_missing` and the watcher terminates on a false alert.
- Fix: when the guard is not alive, re-read `failure.json`, the guard state and the guard exit receipt, and classify from those before reporting `supervisor_missing`.
- The tests do not cover this ordering.

**B4 — MEDIUM — the alert and callback path can die silently after a multi-day watch (`watch_run.py:99-115`).**
- `:102` and `:112` open with `"x"`, but there is no startup check. A leftover alert or callback log from an earlier watcher raises `FileExistsError` only at terminal time, so no callback is sent and state stays at `watching`.
- `c["codex"]`, `c["thread_id"]`, `c["model"]`, `c["guard"]` and the paths are not validated at startup. A missing `codex` key surfaces only after the alert is written.
- `subprocess.run(..., timeout=45)` at `:113` does not catch `TimeoutExpired` or `OSError`, so the `callback_failed` state is never written and state stays at `terminal_evidence_observed`.
- `stdin` is inherited for the callback; it should be `DEVNULL`.
- The message at `:106-107` hardcodes the alert path, while the file is written to `c["task_dir"]`. Use `str(alert_path)` or assert the two are equal.
- Fix: validate keys and the absence of alert/log files before the loop, wrap the callback in `try/except`, and always save a final status.

**B5 — MEDIUM — the native check's "bounded" and "reaped" claims do not hold on all paths (`launch_native_check.py:84-121`).**
- The child runs in a new session. A SIGTERM or SIGHUP to the launcher skips the `finally` block, leaving the model orphaned on GPU0 with only the CPU-time limit and no wall limit. The record stays at `status="running"`.
- On a normal leader exit there is no `killpg`, so any surviving process-group members are left running while the record says `reaped=True`.
- `:88-89` (reading `/proc` and publishing) run outside the `try`, so a failure there leaves the child unsupervised.
- Fix: install SIGTERM/SIGHUP handlers that raise into the existing `finally`, move `:88-89` inside the `try`, and always do a final `killpg` that tolerates `ProcessLookupError`.

## Non-blocking

- **Short input not pinned** (`launch_native_check.py:58`): the input ref files are neither hash-pinned nor checked against each other. Nothing in source stops the short ref pointing at the full inputs; only the 1200 s limit bounds that. Add an assertion that the short and full path/sha differ.
- **Asserts** (`launch_native_check.py:35-38`): these use `assert`, which is stripped under `-O`. Use explicit raises.
- **Consumed run directory** (`launch_native_check.py:54`): `mkdir` happens before the input-ref read and `bootstrap_spec`, so a failure there uses up the `_01` directory with no record.
- **Unlabelled CPU-limit kill**: an `RLIMIT_CPU` kill is recorded with `termination_reason=None`.
- **Memory poll**: the RSS check covers the leader process only.
- **Failure precedence** (`watch_run.py:41-45`): a guard-forced kill that also produces `failure.json` is reported as `native_failure` without the guard violations. Include the guard hold fields in the evidence.
- **Stale state field**: `monitoring_error` is never cleared from saved state after recovery.
- **Config read** (`watch_run.py:70`): no symlink or size check, unlike `read()`.
- **Exit receipt binding** (`watch_run.py:46-53`): the receipt is not tied to the guard's pid and start ticks. If the guard writes them, compare.
- **Freshness** (`launch_bound_case.py:35`): only checks that `model` is absent. Cache directories are created at `:62-64` before the exclusive bootstrap record at `:65`, and are not checked to lie under the run directory.
- **Test coverage** (`test_watch_run.py`): synthetic and mock-only as stated, with no payloads or signals. It does not cover `alive()` field parsing, `success=False`, the three-error monitoring threshold, expiry, or any of `main()` and the callback.

## Checked and correct

- **`/proc` parsing**: start time at index 19 after the `rsplit(")")`, with zombie and dead states treated as exited.
- **PID reuse**: guarded by start ticks.
- **Completion evidence**: requires the exact three events, profile, lock and input hashes, guard success, and both processes gone.
- **Native failure** is observable before process exit.
- **Watcher isolation**: it sends no signals and makes no model writes.
- **Bound launcher**: `execve` preserves the pid and the inherited resource limits, and the entrypoint is restricted to a single choice.
- **Checkpoint pinning**: event index 0 and time zero are enforced against the proof, lock and inputs.
- **Native check scope**: there is no production role, and the full input is used only with `--checkpoint-only`.

## Not verifiable from the packet

- Whether `bootstrap_spec` already sets `CUDA_VISIBLE_DEVICES` in its returned environment (this decides whether B1 is live or latent).
- How `bootstrap_spec` behaves with `entrypoint=None` for the `verify` role.
- Whether `boot["argv"][0]` is the model process itself or spawns a worker, which determines whether the watcher's model pid is the right one.
- Whether `codex queue --thread … --message … --resume` is a valid invocation.
