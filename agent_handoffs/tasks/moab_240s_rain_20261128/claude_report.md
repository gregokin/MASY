Actual source-only review session00583efe-3e0f-4c15-907a-6ade099295b9, exit0/reaped after72.287s:ACCEPT, no blocking findings. Raw response and exact submitted source hashes retained. Prior failed authentication session retained.

# Verdict: ACCEPT

Source-only review of the eight files in this directory; nothing was executed and no payloads were read. There are no blocking findings, but two items cannot be settled from these sources and rest on Root's checks. This is not a statement about physical completion or scientific validity.

## What I checked

| Item | Result | Where |
|---|---|---|
| CPU guard doubled | `(3600,3610)` → `(7200,7220)`, exact | `run_integrated_240s.py:25`, recorded at `:26` |
| Wall guard doubled | `3660` → `7320`, exact, enforced and recorded consistently | `run_integrated_240s.py:35`, `:26` |
| Other resource guards | Unchanged: file size 64 MiB, core 0, open files 1024, RSS 3 GiB, device 5 GiB, log 4 MiB, 2 GiB free disk, GPU idle probe, UUID pin, 2 s device poll, TERM/3 s/KILL | `run_integrated_240s.py:11-15,25,36-53` |
| Controller diff | Only lines 17, 25, 26 and 35 differ, by my line-by-line reading; `controller.diff` agrees | — |
| Launch command | Byte-identical `-I -B`, lock path and SHA, input SHA, environment | `run_integrated_240s.py:22-23` |
| Source lock | Fresh `R.mkdir()`, qualification set to `0o444`, lock re-verified by SHA at prepare and at launch, and passed to the CLI | `prepare_runtime.py:8,29-33`; `run_integrated_240s.py:9,22` |
| Model package bytes | Commit and package SHA asserted against the acceptance; MAPLE/SYRUP/LEAF also against the constants in `daily_terrain_cuda` | `prepare_runtime.py:22-27` |
| Inputs | Parent validated against the baseline SHA, a fresh directory is created, and exactly one row changes (`2030-06-03 … 6,360` → `24,360`). The 5 mm day (06-02) is untouched, and the script asserts the changed set is exactly `['plan/weather.csv']`. | `prepare_inputs.py:17-18,26-29,40-41` |
| Prior case preserved | Parent is only read, and its manifest SHA is re-asserted afterwards | `prepare_inputs.py:43` |
| Input hashes | Weather hash recomputed from the written bytes; builder hash is of this script; parent SHA recorded; new manifest re-validated | `prepare_inputs.py:31-32,35,39` |
| Audit rain total | `.011` → `.029` (5 + 24 mm), same tolerance | `audit_integrated_240s.py:35` |
| Audit biomass | `final > initial > 0` → `isfinite(final) and final >= 0 and initial > 0`; `growth_updates >= 1` and `withdrawals_accepted == 8` unchanged | `audit_integrated_240s.py:20-21` |
| Audit claims | Scope string disclaims any biomass response or validation; `scientific_validation=False` and `combined_restart=False` kept | `audit_integrated_240s.py:60` |
| Other audit changes | Only the bundle-receipt path, which is the same file addressed absolutely because the task directory moved. All chronology, mask, ledger, ET and class-closure assertions are identical. | `audit_integrated_240s.py:52` |

## Findings

**F1 — Medium, non-blocking, Root to confirm: the docs-only MASY allowance is not encoded in the source.** `prepare_runtime.py:22-24` demands exact commit equality with `four_source_code_acceptance.json` for every name in `tl.MODELS`, and I cannot see `tl.MODELS` or the acceptance file. One of two things is true:
- **MASY is in `tl.MODELS`:** the acceptance file must then list `3062000`, not the tested `672fb2f`, and the docs-only equivalence should be explicitly receipted.
- **MASY is not in `tl.MODELS`:** nothing in this script ties the MASY commit or package SHA to the acceptance. `:25-27` cover only MAPLE, SYRUP and LEAF.

Either way it fails closed or defers to Root's package-equality check, which is the only guard I can point to.

**F2 — Low: lock immutability is only partly visible.** I can confirm the `0o444` on the qualification and the SHA-pinned verification. The lock file's own permissions are set inside `rt.prepare`, which is outside the reviewed files. The controller does not hash `prepared.json` before trusting it (`run_integrated_240s.py:8`), though a tampered reference would still have to pass `rt.verify`; this is unchanged from the previous controller.

**F3 — Low: the kernel cache origin moved.** It was `runtime_06/physical_02/cache` under the prior task and is now `runtime_07/physical_01/cache` (`run_integrated_240s.py:17`). Only the `cupy` and `cuda` subdirectories are copied, which fits "reuse only compiled kernel caches". Their contents are unhashed, and a missing origin silently becomes a cold compile; both were already true.

**F4 — Low: the weather rewrite is text-mode and not line-anchored.** `prepare_inputs.py:25-29` uses `read_text`/`write_text`, so CRLF line endings would be normalised across the whole file, and the match is a substring guarded only by `count == 1`. The effect is confined to `plan/weather.csv` and hashed truthfully. Root's value diff of that file settles it.

**F5 — Low: two receipt values are asserted, not derived.** `prepare_inputs.py:42` is constant arithmetic (`3600*24/360 == 240`), and `total_scenario_rain_mm=29` at `:47` is a literal. Neither is parsed from the written CSV. That 24 mm at 360 mm/h is consumed as a 240 s event depends on model semantics not visible here. The audit checks the 29 mm depth but has no duration assertion.

**F6 — Low: manifest fields inherited from the parent may be stale.** `prepare_inputs.py:30-37` updates only the weather hash, builder hash, `forcing` and `variation`. Any other descriptive field that mentions the old 6 mm storm would carry over. I cannot see the manifest.

**F7 — Nit: the relaxed biomass check admits a non-finite initial value.** At `audit_integrated_240s.py:21`, `initial_biomass_kg > 0` passes for `Infinity`, which the old chained comparison rejected. Adding `math.isfinite(r['initial_biomass_kg'])` would close it. It is an audit-only predicate with no effect on model response.


Narrow F7follow-up session22baa9d0-2428-459f-9a9c-611c8b253b42, exit0/reaped, 23.672s: ACCEPT.

**Verdict: ACCEPT** — no blocking new issue. This is from a source read of the two files only; nothing was executed, and I had no prior version to diff against, so "nothing else changed" rests on my reading of the current file.

**F7 condition (`audit_integrated_240s.py:21`)**

The assert now requires `math.isfinite(final_biomass_kg)`, `final_biomass_kg >= 0`, `math.isfinite(initial_biomass_kg)` and `initial_biomass_kg > 0`.

- **Nonfinite values:** `NaN`, `Infinity` and `-Infinity` in either field are parsed by `json.loads` to floats and fail `isfinite`, so the assert rejects them.
- **Malformed values:** a missing key, `null`, a string, or an integer too large for a float raises `KeyError`, `TypeError` or `OverflowError` rather than `AssertionError`. The audit still aborts before line 61, so no `independent_audit.json` with `passed=True` is written.
- **Report serialisation:** both values written into the report at line 60 are now guaranteed finite, so it cannot contain `NaN` or `Infinity` tokens from these fields.
- **Sign is observed, not assumed:** there is no ordering constraint between initial and final biomass, which matches the F7 note and the report's scope string.

**Preserved checks**

- **Native weekly growth execution:** line 20 still requires `growth_updates >= 1` and `withdrawals_accepted == 8`.
- **Other computational checks, all present as written:**
  - exit and reap status (line 8);
  - chronology and the single full storm on day 3 (lines 9–17);
  - water-reset, wind and restart flags (lines 18–19);
  - array finiteness, mask and nonnegativity (lines 25–30);
  - aggregate water closure against the owner bound, positive evaporation and transpiration, and the 29 mm rain check, which matches F5's 5 + 24 mm (lines 31–35);
  - compiled-runtime SHA (line 36);
  - outlet closure receipts (lines 38–40);
  - per-class sediment closure against the native bound (lines 41–59).
- **Claims:** the report still sets `scientific_validation=False` and `combined_restart=False`.

**Non-blocking observations**

1. Line 21 also requires `initial_biomass_kg > 0`, which is stricter than the "finite" wording in your description and in the F7 note. It is a reasonable guard, but the note could say "finite and positive" to match the code.
2. A JSON boolean `true` would pass the biomass checks, since it counts as a finite number greater than zero. This is implausible from the native writer and does not affect the nonfinite rejection you asked about.
3. Line 9 asserts `r['physical_complete']` as an input gate on the run's own flag. The audit does not itself claim physical completion, and neither do I.

F1–F6 are root dispositions recorded in `root_review_notes.md`; I read them but did not independently verify them, as they concern files outside the two in scope.
