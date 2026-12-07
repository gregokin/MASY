**Verdict: ACCEPT for the reviewed sources only.** I found no confirmed high-severity blocker. This is a source read: nothing was run, and the baseline comparison was a targeted grep of the changed sites plus a read of the first half, not a full diff.

## Three-event coordinator and restart

- **Opt-in isolation holds.** `parse_sequence` admits the three-event sequence schema only together with the three-event input schema (`paired_terrain_runner.py:370`). The input validator also refuses `wind.yaml`/`null.yaml` and the `null` scenario (`:232`, `:257`). Rows must be exactly the three, so there is no fourth row, truncation or zero-rain padding (`:403-409`).
- **Two distinct wind occurrences.** `prepare_wind_occurrences` reads `wind_1.yaml` at index 0 and `wind_2.yaml` at index 1, each checked against its manifest hash (`:452-459`).
- **Terminal wind closes natively.** `wind_2` goes through the same `wind_event` as any other wind: finalizer, handoff, adoption, then the zero-rain capacity return (`:1139-1190`). The loop then checks the boundary and checkpoints it (`:1584-1603`).
- **Completion is the exact schedule.** The old `len(run.accepted) != 4` (baseline `:1540`) became `schedule_fully_accepted` (`:1619`), which is the same condition for every four-event sequence.
- **Restart is sealed.** `restart_identity` gains profile and both schemas only for the three-event sequence (`:1371-1375`). `schedule_events` demands all markers, the exact rows, the sequence SHA and the original full-prefix epoch (`paired_restart.py:189-203`). The cursor is bounded 0..3, and a resume after `water_1` yields only `wind_2`, with the same occurrence index and accounting bound.
- **Cross-family rebinding is refused.** A four-event envelope cannot bind to the three-event run, or the reverse, because `read_restart` compares the canonical identity.
- **Soil guards are intact.** The initial guard is a behaviour-identical hook (`:694-703`, called at `:1330`; baseline inline at `:1259`). The per-occurrence 0.3 m guard is still inline (`:1004`). `WtwRun` and `CurrentRun` override neither, so a 0.05 m bed is refused at setup, as intended.
- **Historical paths.** The only addition they see is `check_schedule` on restart (`:1391`), which cannot newly refuse a valid four-event envelope.

## Supervisor adapter

- **Scope is as claimed.** It executes the hashed vendor bytes, checks the vendor is the four-event one, and sets only `EVENT_IDS`. The vendor reads that global at call time (`reference/supervisor.py:586`, `:595`), so the clock, final-prefix check and the 144000 s per-event wall all follow three events with vendor logic untouched. It sends no signals and never writes the vendor file.
- **Double-read race: real but not high.** The adapter reads the config at `supervisor_wtw.py:121`; the vendor reads it again at `supervisor.py:668`. The vendor's continuous source guard pins the second read, so it does not cover the window.
  - The second read still passes the vendor's full validation: three IDs, production policy, GPU and interpreter allowlists, its own pin, and a startup hash of every pinned file.
  - What a swapped config could lose is only the adapter self-pin and the pins on non-`.py` command files. The runner separately re-verifies its inputs hash at every boundary.
  - The adapter turns a mismatched success into exit 2 (`:202-214`). The residue is that the vendor's exit receipt would still say `success=true` for that run.
  - Suggested hardening, non-blocking: write an adapter amendment receipt on mismatch, or require the config to be read-only in a private directory.
- **Minor pinning gap.** `check_config` only inspects standalone absolute arguments, so `--inputs=/abs/path` would escape the pin requirement (`:142-151`). Use the space-separated form.

## Root glue

- **`prepare_scene.py`** takes heights from the hash-verified GPU1 genesis `elevation_south_first.npy`, and only footprint and georeferencing from the old TIFF. It reads back bitwise: mask, fixed base equal to Z, committed surface equal to Z+0.05, and depth within tolerance (`:77-84`). It does no GPU or transport work and creates its case directory exclusively.
- **`build_genesis.py`** follows the right order: lock and source verification, cache environment bound to the run directory before `import cupy`, UUID equal to lock, spec and `CUDA_VISIBLE_DEVICES` (`:27`).
  - It refuses unless the published surface is bitwise the authored one (`:61`).
  - It then does the eight-holder round-trip digest, two independent device clones with the already-committed predicate, and the depth check.
  - The manifest fields match what `verify_genesis` and `_prepare` require: schema, contract, five artifacts, `native_semantics.shape`.
  - It builds no water owner, rain or evapotranspiration, and its memory use is admitted and bounded.
- **`render_scene_preview.py`** is a plain raster view with correct orientation and an exclusive output.
- **`prepare_runtime.py`** builds a new device-0 lock from the original sources with only the MASY ref replaced.

## Not verifiable from this packet (not blockers)

1. **Movie provenance.** `profile_record()` passes a nested dict and list into `SurfaceHistory` provenance (`paired_terrain_runner.py:1561`). `masy.sequential_movies` is not supplied. If it accepts only scalars, a three-event run fails at stage `movie`, before any event.
2. **Entrypoint mismatch.** `build_genesis.py:35` asks `bootstrap_spec` for `masy.paired_current_runner:main`, while `prepare_runtime.py` locks a single `--entrypoint`. If the new lock names `masy.paired_wtw_runner:main` and `tr._bootstrap_spec` (not supplied) checks membership, genesis refuses after creating its output directory. Either way it fails closed.
3. **Qualified status.** `prepare_runtime.py:18` writes `status='qualified'` unconditionally. Root's acceptance gate is procedural, not enforced by the script, so the lock should not be read as GPU or physics qualification.
4. **Regional plane.** `reference_regional_slope.npz` is refit from the new relaxed+5 cm surface (`prepare_scene.py:85`). It is self-consistent for this case but, depending on `slope.yaml`, not identical to the GPU1 plane. This may matter for the "same regional flow" intent.
5. **Native signatures.** `save_state_snapshot` and other native call signatures were not checkable without the upstream source.
6. **Replay refusal placement.** `WtwRun.__init__` refuses `--replay-reference` after the output directory is created and outside the failure handler (`paired_terrain_runner.py:1526-1528`). It is cosmetic.

This acceptance does not qualify GPU execution, model physics, the shallow-soil profile, or future transport completion.
