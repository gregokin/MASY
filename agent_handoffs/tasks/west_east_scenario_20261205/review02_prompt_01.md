Narrow source-only follow-up. Read/Glob/Grep only in cwd; no shell/agents/outside files/data/execution. Give ACCEPT or concrete remaining blockers. The previous review accepted the runner extension/launcher and found B1 in preflight; see previous report below. Only validate_preflight.py and descriptive docs changed.

B1 fixes: BOTH required default wind.yaml and native-admitted case/wind.yaml must have the exact hash of wind_1.yaml, whose actual parsed shape/directions/shear/durations are checked. They intentionally differ from the base null case so the native admitted case/default record matches the new first physical wind; no arbitrary changed bytes remain. Base scenario CSV is independently hash-checked, parsed v1, and all keys except schema/events must exactly match the new scenario (including every chunk/limit/movie control). Native setup wind_events must match every actual parsed file/occurrence ID/hash/index/duration/block count. Floats are normalized explicitly in comparisons.

Root performed9 local control checks: genuine declared inputs/occurrences pass; altered chunk, both event/recession limits, both movie intervals, default wind hash, case wind hash and native setup's second occurrence identity all refuse. Actual parsed block fields are floats. No native arrays/logs/forcing datasets have been submitted. Extra SOURCE files show paired_current_wind export, parser types and native downwind direction convention. Descriptive docs now coverv2/current-only/defaults/restart bounds.

The unchanged runner source accepted in the first review is being committed to an isolated source branch for real tiny cold GPU/restart qualification; no production is launched until this control review and full-domain checkpoint validation pass. The source-only review is not scientific/native performance acceptance. No new solver/upstream upgrade/new null variant/active-event restart or unrelated change requested.

Previous review:
**Verdict: ACCEPT the runner extension and `launch_scenario.py` at source level; one blocking defect in `validate_preflight.py`.** Nothing was executed; this is a read-only source review.

## Blocking defect

**B1 — the preflight receipt asserts input equality it does not check** (`validate_preflight.py:45-51`, `:67`, `:95`).

- **`wind.yaml` and `case/wind.yaml` may hold any bytes.** Both are in `changed`, and nothing later inspects them. Under sequence.v2 no event row consumes `wind.yaml`, so the packet gives no reason for it to differ from the base.
- **`case/wind.yaml` is the more serious one.** `case/**` is what native admission compiles (`paired_terrain_runner.py:1157-1164`). The validator's other checks (soil config hash, shape, active count, holder digest, genesis) would not catch a changed case file.
- **Most of `scenario.csv` is unchecked.** Only `water_duration_s` and `water_intensity_mm_h` are compared. `event_chunk_s`, `max_event_calls`, `max_recession_occurrences` and both movie intervals can differ from the completed baseline.
- **The receipt still records `non_wind_inputs_equal=True`**, and the error text says "only the declared wind/sequence inputs may differ".

Fix, within scope:
1. Remove `wind.yaml` and `case/wind.yaml` from `changed`. If either really must differ, state why and bind its content with a native check.
2. Parse the base `scenario.csv` as v1 and require every key except `schema` and `events` to equal the new sequence.

I could not tell from the packet what `case/wind.yaml` contains. If it is byte-identical to the base in the real inputs, step 1 costs nothing.

## Confirm before the controls are hashed (not blocking)

**The exact wind comparisons may refuse a correct file** (`validate_preflight.py:64-65`). The check compares `b.shear_velocity_m_s != 0.8`, `b.direction_deg != 90.0/270.0` and `b.duration_s != 300.0` as bare floats. `daily_csv.parse_wind_yaml` is not in the packet, and the new tests wrap every block field in `float(...)`. If the fields are `Fraction` or `Decimal`, `0.8` never compares equal and preflight always refuses. That fails closed, but fixing it after acceptance changes a hashed control. Use `float(b.x)` on each field, or confirm the field type.

## What I checked and found sound

**Runner extension**
- **Opt-in only:** v2 needs the current input schema, the `wind` kind and both files declared together. The old input schema still refuses the new names as unexpected paths, and v1 with declared per-event files is refused.
- **Distinct hashed file per event:** each row reads its own frozen file and is checked against its own manifest hash. Index and occurrence id come from row position, so `wind_2` is index 1 on a restart too.
- **Native identities preserved:** occurrences are kept exactly as the native reader returns them.
- **Accounting:** the bound is the maximum over both occurrences, using the same formula as the baseline.
- **Legacy v1 unchanged:** the parse result has no `schema` key, so the restart sequence digest is unchanged. `wind_file` stays in setup and no `wind_events` is added.
- **Restart:** identity binds the manifest hash and the parsed-sequence digest (which includes the v2 schema and file names). The cursor uses the same four fixed event ids.
- **Placeholder fixtures:** inputs without the per-event names keep metadata-only validation.
- **`wind_file` removal:** no reader of that setup key exists in `paired_restart.py` or the supervisor.
- **Patch versus baseline:** function offsets between baseline and candidate match the hunk sizes (+18, +81, +82), and baseline uses of `outer` and `wind_file` sit inside the hunks. This is a structural check, not a line-by-line diff.

**Launcher**
- **Predecessor gate:** the field names match the supervisor's exit receipt, and the `/proc` start-ticks index is correct.
- **Acceptance and lock:** evidence, controls, lock and input manifest are all hash-checked; lock sources must be read-only non-symlinks.
- **Run directory:** it must be the declared one with no existing `model/`.
- **Production:** it requires the matching receipt, unchanged artifacts and a cursor-0, clock-zero, boundary checkpoint with matching lock, input and hydraulic identity.
- **Wall limit:** 40 h per event is the unchanged supervisor constant (`event_wall_s=144000`).

**Preflight validator, apart from B1**
- **Mapping:** `wind_1` → `wind_1.yaml` at 90° and `wind_2` → `wind_2.yaml` at 270°, which is west then east under your stated downwind convention.
- **Forcing shape:** 24 blocks of 300 s, 7200 s total, with 600 s / 360 mm/h rain.
- **Checkpoint:** setup equals the checkpoint's setup, the epoch is original, receipts are empty and the native payload is re-hashed.

## Minor, non-blocking
- The validator never compares `setup["wind_events"]` against the occurrences it reads itself; this is a cheap cross-check to add.
- `docs/paired_terrain_runner.md` still describes only v1 and the old allowed file names.
- `test_launch_scenario.py` does not exercise `main()` or anything in `validate_preflight.py`.
- Leftover wording from the null copy: "GPU1", "scenario A", and the test module name `null_launch_under_test`.

## Not verifiable from this packet
- `masy.paired_current_wind`, `daily_csv` and the `triplet_*` runtime and lock modules are not included. I could not confirm that `paired_current_wind` exports `SequentialWindOccurrence`, the block field types, or `bootstrap_spec`/`verify` behaviour.
- The native meaning of `direction_deg` as downwind is taken from your statement.
