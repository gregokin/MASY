The three-event orchestration, restart support and guard adapter are written, but **nothing was executed: no tests, no import, not even a syntax check**. As delivered, the WTW profile will still refuse the 5 cm bed, because the ≥0.3 m soil guards are preserved as instructed.

## Files
| File | Status |
|---|---|
| `src/masy/paired_terrain_runner.py` | edited |
| `src/masy/paired_restart.py` | edited |
| `src/masy/paired_wtw_runner.py` | new |
| `controls/supervisor_wtw.py` | new |
| `tests/test_paired_wtw.py` | new |
| `tests/test_supervisor_wtw.py` | new |

`reference/supervisor.py` and all other sources are untouched.

## Interfaces

**Runner (`paired_terrain_runner.py`)**
- New constants: `WTW_INPUT_SCHEMA = "masy.paired_bare_inputs.wtw.v1"`, `WTW_SEQUENCE_SCHEMA = "masy.bare_wind_water_wind_sequence.v1"`, `WTW_EVENT_ROWS`, `WTW_REQUIRED_FILES`.
- `validate_inputs(schema=WTW_INPUT_SCHEMA)` requires both `wind_1.yaml` and `wind_2.yaml`, the `wind` scenario and the `hydraulics` control, and always parses the sequence from the hashed bytes.
- `parse_sequence` admits the WTW sequence only with the WTW input schema and vice versa, with exactly the three rows. The v1 and v2 paths still demand exactly four rows, and the default schema is unchanged.
- `remaining_events(sequence, cursor)` now drives the `_execute` loop.
- `schedule_fully_accepted(sequence, accepted)` replaces `len(run.accepted) != 4`. It compares accepted IDs and types to the resolved rows, so historical profiles still need four.
- `_Run.validate_initial_soil_depth(owner, mask)` holds the same `< 0.3` refusal and message, and `_prepare` calls it. No profile overrides it.
- `_Run.profile_record()` returns `{}` by default and is merged into the result and the SurfaceHistory provenance.
- For the WTW sequence only, the restart identity gains `profile`, `input_schema` and `sequence_schema` beside the existing `sequence_sha256`.
- On restart, `check_schedule(envelope, run.sequence)` runs before the native restore.

**Entry (`masy.paired_wtw_runner:main`)**
- `PROFILE = "masy.paired_wtw_runner.cuda.v1"`, with `INPUT_SCHEMA`, `SEQUENCE_SCHEMA` and `EVENT_IDS`.
- `WtwRun(CurrentRun)` overrides only `profile`, `validate_inputs`, `__init__` (refuses `--replay-reference`) and `profile_record`.
- It calls `paired._main` with `CurrentTerrainCudaRuntimeContext`.
- Wind 2 closes through the inherited `wind_event`: native finalization, handoff, then the zero-rain surface-return recession.

**Restart (`paired_restart.py`)**
- `schedule_events(value)` returns the four historical events unless a WTW marker is present.
- If any marker is present, it requires all of: the profile and both schemas in the identity, the exact three rows in `setup.sequence`, `identity.sequence_sha256` equal to that sequence's canonical digest, and the original full-prefix epoch.
- `validate_envelope` bounds the cursor by that schedule (0..3 for WTW, 0..4 otherwise).
- `save_restart` takes its label from the same schedule; historical names are identical.
- `_EVENTS`, `SCHEMA` and the legacy envelope layout are unchanged.

**Guard (`controls/supervisor_wtw.py`)**
- CLI: `--vendor PATH --vendor-sha256 SHA --mode attach|spawn --config JSON`.
- `load_vendor` reads the vendor once, checks the external SHA, executes those exact bytes, and refuses unless it is the reviewed four-event supervisor (event tuple, config schema, production policy).
- `check_config` requires:
  - exactly the three IDs;
  - the unchanged production policy (144000 s per event);
  - `expected_sha256` pinning the adapter and the vendor;
  - every absolute file argument of the model command pinned, plus `input_manifest.json` of any directory argument.
- `bind_three_events` sets only `vendor.EVENT_IDS`; then the vendor's own `main` runs.
- It writes an exclusive identity receipt at `<state_path>.wtw_adapter.json`, removed if the vendor refuses before creating state.

## Limitations
- **Thin bed still refused.** The hook covers only the initial guard. The per-occurrence guard in `_Run.water` and the fixed three 0.1 m layers in `native_soil_config` are untouched, so a later shallow profile needs a reviewed change there too.
- **Runtime lock.** The new entry point and modules must be qualified in the source lock by Root.
- **Inputs.** A WTW manifest must not declare `wind.yaml` or `null.yaml`; they are refused as unexpected paths. Forcing values (direction, u*, block count) are not hardcoded in the profile.
- **Legacy edge behaviour.** An unaccepted schedule at final accounting now raises code `incomplete` instead of `accounting`. A legacy restart gets the extra `check_schedule`, which should always pass given the identity match.
- **Unseen module.** `masy.paired_legacy_recovery` was not in the reference set; I assumed its accepted rows carry `event_type`, as the envelope validator requires.
- **Adapter config read twice.** The adapter reads the config, then the vendor reads it again. A mismatch is caught only after the vendor exits 0 (adapter returns 2); the vendor's exit receipt would still say success.
- **Controller identity.** The vendor's `launch.json` "controller" hash and `controller_source.py` remain the vendor's. The adapter's identity lives in the config pins and its sibling receipt.
- **Stale vendor text.** The vendor's event-ID refusal message still names four events.
- **CPU cap.** The aggregate CPU limit stays 576000 s (the original 4×40 h).
- **Pinned file size.** Pinned files must be ≤4 MiB, the vendor's hashing cap.
- **Vendor hash.** It is supplied on the CLI, not embedded. The tests compute it from the file under test, so they do not pin the reviewed hash.
- **GPU0.** I did not confirm that GPU0's UUID is in the vendor allowlist.

## Tests NOT RUN
- `tests/test_paired_wtw.py` covers:
  - legacy schemas and four-event results unchanged;
  - WTW parsing with wrong, extra and fourth rows, and schema confusion;
  - input admission and native parsing of both wind records (90/270, 24×300 s);
  - exact-schedule completion;
  - restart cursor, sequence, profile and SHA checks, resume after water 1, and the terminal clock;
  - the soil hook default.
- `tests/test_supervisor_wtw.py` covers:
  - the vendor pin;
  - the single attribute change;
  - unchanged vendor signal, resource and completion code;
  - three-ID validation;
  - config pinning;
  - entry refusals.
- The supervisor tests locate the vendor via `MASY_WTW_VENDOR_SUPERVISOR` or `reference/supervisor.py`, and skip if neither exists.
