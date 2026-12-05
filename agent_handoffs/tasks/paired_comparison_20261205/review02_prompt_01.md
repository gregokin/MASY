Review only postprocess_pair.py and run_render.py under cwd, read-only source-only. No outside files, shell, execution, agents, saved datasets/logs. Scope remains postprocessing already-completed simulations; no solver/model changes. Give ACCEPT or concrete remaining blocking defects. This is the narrow follow-up to the previous review below. All four blocking findings and the actionable clock/caption/legend/strictness recommendations have been addressed in postprocess_pair.py. The native occurrence schema has clocks start_s/start_s_hex/end_s/end_s_hex and rain_end_s_hex, native_audit water/sediment/quiet, per_event has sediment_export_by_class_kg, and the cumulative object has corresponding float and exact Fraction lists. Those field names were checked locally, no payloads provided. A is explicitly one recovered water2-only accounting epoch; B exactly two storms, single class. The root will locally hash-bind actual immutable plans/setup/locks, validate native completions and all movies, and keep saved data local. Fresh directories and receipt-last are intentional; failures are retained without overwriting/restarting physics. No generalization or new features needed.

Previous source review:

**Verdict: NOT ACCEPT yet.** `postprocess_pair.py` has four small fail-open gaps in evidence binding and accounting guards; each has a one- or two-line remedy. `run_render.py` is acceptable as inherited. This is a source-only read; nothing was executed, and I could not see the native result schema, so key names in the remedies are by analogy with the existing checks.

## Blocking defects

1. **Setup files are not hash-bound** (`postprocess_pair.py:35`, used at `:68-72`). `a_original_setup` and `b_setup` drive the initial-holder-digest and soil-config equality gate, but they are not in the `required` set, so nothing forces them into `references`.
   - Remedy: add `'a_original_setup'` and `'b_setup'` to the tuple at `:35`.

2. **A's water2-only epoch is asserted nowhere in code** (`:83-86`). `aw2` is read from A's `cumulative` tally, and the only tie is equality with the baseline's own `second_water.export_kg`. If that cumulative ever covered water1, `aw1+aw2` would double-count and still pass. A's water occurrence audit is also never checked, while the report at `:197` says both scenarios have "accepted native water/sediment audits".
   - Remedy: require `a['sediment_budget']['covers_full_prefix'] is False`.
   - Remedy: require A's `water.occurrences` to be exactly one water_2 entry passing the same closes/quiet/residual test as `:92-93`.
   - Remedy: reword `:197` to say A's first-water audit record was not retained.

3. **B audit loop is vacuous and the class index is unguarded** (`:88-93`). An empty or one-entry `occurrences` list passes, so "verify each quiet/closed audit" is not enforced. Every tally takes `[0]` without checking there is a single class, so a multi-class result would silently under-report.
   - Remedy: require exactly two occurrences identified in order as water_1 and water_2.
   - Remedy: require `len(...)==1` on each `sediment_export_by_class_kg` list, on `..._exact`, and on `class_closure_residual_kg`.

4. **The "smaller than 1 mm" claim is hard-coded, not gated** (`:152`, `:208`). The envelope check at `:108` only bounds B by A's roughly 1 m delta scale, yet five movies and the Markdown state sub-millimetre change unconditionally.
   - Remedy: add `if delta>=1.0: raise` after the scan at `:106`, or format the measured `delta` into the text.

## Non-blocking recommendations

- **Rain duration:** `:144` hard-codes `600` s for the rain/recession caption. The A renderer took `rain_duration_s` from the plan and validated it against event lengths; do the same here.
- **Clock receipt binding:** `a_clock_receipt` is hash-bound but not tied to the A history. Add `clock['source_history_manifest_sha256']==sha(ar/'manifest.json')` and `clock['model_end_s_hex']==arows[-1]['physical_time_s_hex']`.
- **Strictness:** `:46` uses truthiness for `complete`, `physical_complete` and `movie_history_complete`; the reference uses `is True`. `:138` uses float `end_s` without checking it against `end_s_hex`.
- **Captions:** non-uniform movies print the history's `row['phase']` verbatim, so a null event may read "null_1 / wind" if that is what the history recorded. The caption at `:152` says "B", which viewers will not understand.
- **Bar chart:** the `+0.035` label offset at `:183` is absolute kg, not scaled to the bars. The "Water 1" legend swatch may inherit the hatch, implying B's first storm is also an estimate.
- **Partial outputs:** MP4s are written straight to their final names. The receipt-last ordering makes this safe, but a failed run leaves the fresh directories occupied.

## Checked and sound

- **Common clock:** `i*axis_end/449 == i*expected_step` is an exact Fraction identity against A's receipt, so the B 15 s movie uses A's axis with no rescaling, and the axis cannot truncate B (`:136`).
- **Causality and hold:** `bisect_right-1` selects the latest snapshot at or before the target, frame 0 is forced to the initial row, and frames after B's end hold the last row with phase `complete`. The caption shows both the common clock and the recorded surface time.
- **No interpolation, originals untouched:** fields are loaded per frame with a hash check, dtype/shape/finite/non-negative checks, and no writes under either history. Output directories must be fresh and outside both histories.
- **Source-unchanged claim:** the final `verify_plan` plus `open_history` on both histories re-hashes every frame before the receipt is written.
- **Colour bounds:** the full B scan fails closed if it exceeds A's envelope; the own-scale delta movie is separately named and labelled.
- **Accounting arithmetic:** `aw1` is the wind_1 minus water_1 inventory loss in kg and must equal the baseline's estimate; `aw2` is added once; B's two per-event tallies must sum exactly to the Fraction cumulative. The CSV has six columns in both rows, and a zero B total fails before any output is created.
- **Supervisor:** `run_render.py` applies empty CUDA, nice 10, CPU 900 s, wall 1200 s, a 4 MiB log cap, its own session, kills only its own process group, reaps, and writes exclusive-create receipts.
- **Cost:** about 1,550 encoded frames plus roughly 1,500 small hashed frame loads; whether that fits the 900 s CPU limit I cannot confirm from source, but overrun fails closed.
