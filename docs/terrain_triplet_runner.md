# Irregular terrain triplet runner

Current bounded computational result and exact tested sources: [completed Moab/Jornada eight-day check](terrain_triplet_readiness_20261128.md). The 240-second, 24 mm storm case completed both winds, daily E/T and weekly growth on the frozen integration sources. The [earlier one-hour attempt](terrain_triplet_readiness_20261124.md) retains its separate incomplete outcome. Scientific validation, larger/longer cases and combined physical restart remain separate qualifications.

The separately selected `masy.daily_wind_water_growth.terrain_cuda.v1` profile connects actual MAPLE, SYRUP and LEAF on a Dense CUDA bed with a fixed base and irregular physical footprint. MAPLE owns the frozen regional plane, local FFT completion/padding, wind, creep, avalanching and sediment. SYRUP owns every water update. LEAF supplies daily demand/allocation/feedback and weekly growth. Wind assumes dry soil, including over wet/ponded cells, while preserving real water. Moisture suppression remains a known approximation.

This bounded runner accepts one 200um class, <=16384cells, an explicit matrix-only Jornada soil configuration and same-year daily scenarios. The scientific parameters and forcing are illustrative; annual vegetation orchestration, combined restart, windowed/large capacity and scientific validation are outside this qualification. Native solver substeps retain their own clocks; weather and plant-demand cadence is daily. Extra wind/rain/recession duration is added to realized elapsed time without daily E/T/growth catch-up.

`tools/prepare_moab_hybrid.py` uses explicit `--maple-case`, `--leaf-case`, `--syrup-root` and a new `--output`. It writes an exact 128x128 crop of MAPLE's Moab Stream3 DEM/base, its real exterior ring, synthetic10%grass+10%shrubs and 8 days of forcing. The approved root curves are remapped and normalized over0–10,10–20,20–30cm. Trial seed/patch initialization settings and Jornada defaults are copied from the selected inputs, with hashes. No transport runs during preparation.

Runtime preparation requires an independently accepted four-source qualification and genuine MAPLE bundle. Code qualification is distinct from physical execution. Existing profiles and locks keep their own sources and names.

```
/home/okin/MAPLE/.venv/bin/python -I -B tools/masy_triplet.py prepare --runtime terrain-cuda --qualification QUALIFICATION --qualification-sha256 SHA --destination CODE
/home/okin/MAPLE/.venv/bin/python -I -B tools/masy_triplet.py verify --runtime terrain-cuda --lock LOCK --lock-sha256 SHA
/home/okin/MAPLE/.venv/bin/python -I -B tools/masy_triplet.py run-terrain --lock LOCK --lock-sha256 SHA --inputs INPUTS --inputs-sha256 INPUT_MANIFEST_SHA --output NEW_OUTPUT --run-dir RUN_DIR
```

The caller supplies an existing private run directory, its home/tmp/cache subdirectories and finite process/RSS/device budgets. The CLI replaces itself with the genuine cold worker so one owned PID/process group can be supervised. Its device UUID comes from the explicit lock; it never chooses another device automatically. All simulation payloads and raw logs remain local.

The input manifest and every referenced input are checked, then copied into a verified run-owned snapshot. Wind occurs before daily rain. Rain at exactly 5 mm takes SYRUP's reduced attempt; above-threshold rain uses native runoff and genuine recession. A failed reduced attempt can request the full storm without applying rain twice. After a storm, daily PET uses the actual current world terrain. Both plants and soil use that same field.

The hybrid controls explicitly select `outlet_boundary_policy: close_uphill_at_water_boundary` (user direction, 2026-11-23 Pacific / 2026-11-24 UTC). Before daily water processing or a new water occurrence, SYRUP closes previously declared outlet faces whose current committed bed is level with or below the unchanged observed exterior ring. Remaining downhill outlets use the existing native boundary law. No exterior elevation is lowered, and water inventories remain intact. This compatibility change requires a real routing rebuild; ordinary rerouting continues to use MAPLE's configured displacement threshold. Previously closed faces are not reopened by this test rule. An outlet that becomes unsupported during an active storm still triggers the native refusal.

This is a temporary test approximation. The SYRUP developer follow-up is `docs/subsurface_hydrology/masy_boundary_followup_20261124.md` in the SYRUP integration branch: define evolving outlet, reopening and stage/backwater behavior, and qualify flux, provenance and restart treatment. Existing fixed-outlet profiles retain their behavior.

Outputs include accepted-day receipts, generation details, native routing/water/plant ledgers, exact source/device identities and a bounded actual compiled-library/cache census. `physical_result.json` survives a later verification failure. Diagnostic arrays are explicitly not restart files. No completed combined checkpoint is implied by successful day receipts.
