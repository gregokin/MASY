Initial review767661af failed DNS before review and was reaped.

Review reading is finished; here is the verdict.

**NOT ACCEPT — 4 blockers.** The observer itself is sound; the blockers are in qualification, the probe, the launcher environment and the log-failure latch. I could not see `baseline.json`, `launch_contract.json`, `qualification_acceptance.json`, the supervisor config or `triplet_terrain_runtime`, so anything depending on those is marked as a required check.

## Blockers

**B1 — MASY "only observer changed" is not enforced** (`prepare_runtime.py:19-34`)
- Only the files listed in `acceptance['masy_source_files']` are compared (working tree and commit rows); every other MASY file in `refs/heads/run/water2-diagnostic-20261202` is unconstrained against the original qualified MASY.
- Three commits on this branch post-date the launch commit (rendering, supervision), so unrelated MASY changes could ride in silently.
- Needed: assert the new `q['sources']['masy']['files']` equals `old['sources']['masy']['files']` except an explicit allowlist of changed/added paths, each hash-bound in the acceptance.

**B2 — `native_probe.py` cannot write its receipt, and its "genuine native under lock" claim is unproven**
- `native_probe.py:47,67-69`: `audit=event.audit(...)` is dumped raw, but the native audit carries `"quiet": state.quiet`, a `PondQuiet` dataclass (`native_pond_event.py:1626`). `json.dumps` raises `TypeError` after all asserts pass, so no receipt is written.
- `native_probe.py:65`: the audit `==` comparison is fragile if any audit value is NaN or an array.
- `native_probe.py:25-29`: the helper is exec'd from the live `/home/okin/SYRUP/tests/...` tree. Its SHA is recorded but compared to nothing, and it may alter `sys.path`.
- Fixture scope: nothing shows the 12-cell case produces a single rejection, so the exception path (the purpose of the retry) may never run against real `HydraulicStepRejected`.
- Needed:
  - serialise the audit (via `_plain` or `metadata`);
  - bind the helper SHA to the locked SYRUP commit blob;
  - assert every loaded `maple*`/`maple_syrup*` `__file__` lies under the lock objects;
  - assert at least one `native_step_exception` row, or state that scope explicitly in the receipt.

**B3 — launcher adds `PYTHONWARNINGS=always`** (`launch_replay.py:50-51`)
- This prints every recurrence of a warning. A repeating RuntimeWarning near the blow-up would pass the supervisor's 4 MiB stderr cap (`supervisor.py:917-922`).
- The result is a non-resumable SIGSTOP hold before `failure()` runs, stranding the evidence at the moment of interest.
- It is also an unrecorded difference from the original environment unless the original had it.
- Needed: drop it (or use `default`), and diff the full exec'd env against the original bootstrap record. `spec['env']` replaces the supervisor's env wholesale; I could not verify that.

**B4 — log failures do not always stop before the next step** (`water_diagnostics.py:72-75, 101-109`)
- `sync()` does not latch `self.failed`, so an fsync error in the exception path is swallowed by `except Exception: pass` and stepping continues.
- Record arguments (`float(state.t_s)`, `metadata(kwargs)`, `str(exc)`, `format_exception`) are evaluated outside `write()`'s latch, so a failure there silently drops the record.
- Both contradict the stated invariant and the doc (`paired_terrain_runner.md:56-58`).
- Needed: latch any exception raised in the handler; add tests for both cases.

## High / medium (fix before launch unless noted)

- **H1 — host numpy scalar values are dropped** (`water_diagnostics.py:28-39`). `np.float64`, `np.int64` and 0-d arrays have `shape`/`dtype`, so they hit the array branch and the `.item()` branch is dead. The docstring's "represented exactly" is false for them. Fix: route host `shape == ()` values through `.item()` first; add a test.
- **H2 — `assert` is the only gate** in `prepare_runtime.py` (lines 15-34) and `native_probe.py`. Under `-O` or `PYTHONOPTIMIZE` every source and acceptance check vanishes. Use explicit raises.
- **M1 — `failure()` runs the large snapshot before `failure.json` exists** (`paired_terrain_runner.py:565-593`). An RSS-guard hold or a kill during the dump loses the traceback record. Write `failure.json` first, then rewrite after the dump.
- **M2 — one non-finite scalar discards the whole native audit** (`paired_terrain_runner.py:695`). `_plain` raises and only an error string survives. Fall back to `metadata(audit)`, which is hex-preserving.
- **M3 — launcher inputs are not bound by the launcher itself** (`launch_replay.py:11-12, 39`). `baseline.json` and `launch_contract.json` are read unhashed, and `kind == 'wind'` is hard-coded. The supervisor config's `expected_sha256` must list both files plus `prepared.json`; confirm the failed original was the wind scenario.
- **M4 — reproduction is unproven by construction** given the changed interpreter. Required afterwards (not a launch blocker): compare the replayed boundary NPZ arrays, accepted clocks and inventories for `wind_1`/`water_1`/`wind_2` against the original, and diff `compiled_runtime.json`.
- **M5 — journal budget risk.** Hitting the 512 MiB or 4 MiB-per-record cap aborts a multi-day replay. Estimate it from the original run's `n_rejected_attempts` times roughly 3-5 KB per record before launch.

## Low

- **L1** — `active_water_state` is not updated after `settle_retaining_water` (`paired_terrain_runner.py:807-808`), so a later failure may dump or mislabel the pre-settle state, or get a payload-registry refusal.
- **L2** — `RLIMIT_FSIZE` is 2 GiB per file (`supervisor.py:42`) against the stated 4 GiB aggregate; an oversize NPZ gives a recorded `EFBIG`, not a crash. Local output can exceed the 8 GiB free-disk floor.
- **L3** — `observed_step_attempts` and `observed_step_exceptions` are run-cumulative, not per call; say so in the record.
- **L4** — `paired_terrain_runner.md:37-39` still says "two optional flags".

## Verified sound

- **Observer pass-through**: `PondEvent` has an instance `__dict__`, and `evolve` is the only caller of `self.step` (`native_pond_event.py:1383`). The adapter delegates once, returns the result untouched, bare-re-raises the same exception, and removes the slot in `finally`, so the `type(event) is PondEvent` checks are unaffected.
- **No device reads during stepping**, and no extra array lifetime beyond what the runner's own locals already hold.
- **Snapshot caller**: `current_payload(state.hydraulic.soil_water_m)` and `audit(state)` are valid for the state selected on both the `min_dt` return and the exception path.
- **Omission count** (`n_rejected_attempts - len(rejections)`) is truthful.
- **Restore refusal claim** (`native_floating_checkpoint_cuda.py:276`) is confirmed.
- **Supervisor guards** cover the launcher: `.py` arguments are hashed and re-checked, and the launcher verifies frozen MASY before importing it.

## Test coverage gaps

The three tests cover the retention-limit bypass, identity re-raise, restore and stop-after-write-failure. Nothing covers:
- B4 (fsync and argument-construction failures);
- H1 (numpy scalars, NaN/inf);
- `save_active_water_diagnostic`;
- the runner's `finally` state selection;
- the record cap;
- the real `evolve` retry loop.

Follow-up accb5b5e:

**ACCEPT** — no remaining correctness blockers in the changed source. This is source-only: nothing was run, and I could not see `triplet_terrain_runtime` (`verify_imports`, `bootstrap_spec`), the probe fixtures, or any of the JSON contracts/config.

## Fixes confirmed in code

- **B1** (`prepare_runtime.py:36-43`): removed files are refused, the changed/added set must be exactly the two paths, and it must equal the acceptance hashes. MAPLE/SYRUP/LEAF records must equal the original.
- **B2** (`native_probe.py:29-37, 55, 75`): the audit goes through `_plain`, fixtures are hash- and commit-bound from the local `probe_fixtures`, there is no live-tree exec, and the receipt states the success-path-only scope.
- **B3** (`launch_replay.py:52-53`): `PYTHONWARNINGS` is gone.
- **B4** (`water_diagnostics.py:87-94, 127-129`): fsync and record-construction failures both latch, and the native exception is still re-raised unchanged. A latched `ValueError` passes through native `evolve`'s `except ValueError` on a dense bed, so it stops the run.
- **H1** (`water_diagnostics.py:30-32`): host 0-d values go through `.item()`; device 0-d values stay metadata.
- **M1, M2, L1**: `failure.json` is written before the large dump; the audit falls back to hex metadata; the active state is updated after settle.
- **Rotation** (`water_diagnostics.py:65-74`): sync, close, exclusive-open of the next part, with per-part and total accounting; any failure in that sequence latches.
- **Reference gate** (`paired_terrain_runner.py:718-760, 1304`):
  - It runs after the boundary dump and before the event is accepted.
  - The manifest and each reference NPZ are SHA-bound.
  - The clock is compared by hex; arrays are compared by dtype, shape and raw bytes, so signed zero and NaN payloads are caught.
  - 0-d arrays are safe because `ascontiguousarray` promotes them to 1-d.
  - A missing current dump fails closed.
  - Argparse forces boundary and detailed diagnostics on with it.

## Check before launch (none needs a source change)

1. **Gate size cap**: the gate refuses if the uncompressed sizes of the reference and replayed NPZ together exceed 512 MiB (`paired_terrain_runner.py:743-746`). If one original boundary NPZ is over about 256 MiB uncompressed, the replay aborts deterministically after `wind_1`. Sum the uncompressed sizes in the three reference NPZs first.
2. **B1 file table**: the delta check allows exactly two `src/masy/` paths. If the qualification file table also lists `tests/` or `docs/`, the new test and doc edit will make `prepare_runtime` refuse. That fails closed, but the commit must be shaped accordingly.
3. **Env diff**: the launcher records the exec'd env (`launch_replay.py:54-56`) but does not diff it against the original bootstrap. That diff is still a manual step.
4. **Leftover asserts**: `capture_environment.py:10, 24, 27` still uses `assert`. It is a recorder, not a gate, but it is inconsistent with the H2 claim.
5. **Supervisor bindings**: I have not seen the config. `expected_sha256` must cover `baseline.json`, `launch_contract.json`, `prepared.json` and `replay_reference_LOCAL_ONLY.json`, since the launcher reads the first two unhashed.
