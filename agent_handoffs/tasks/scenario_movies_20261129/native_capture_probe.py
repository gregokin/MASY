"""Actual native CPU storm: diagnostic reads must preserve exact final physics."""
from pathlib import Path
import hashlib
import json
import os
import sys
import time
from types import SimpleNamespace as NS

T = Path(__file__).resolve().parent
P = T.parent/'poststorm_daily_cfl_20261128'
O = T.parent/'current_triplet_irregular_20261123'
os.environ['NUMBA_CACHE_DIR'] = str(T/'cpu_cache/numba')
Path(os.environ['NUMBA_CACHE_DIR']).mkdir(parents=True, exist_ok=True)
lock = json.loads((P/'runtime_01/code/triplet_lock.json').read_text())
bundle = Path(json.loads((O/'maple_runtime_02/Root_bundle_receipt_02.json').read_text())['target'])
syrup = Path(lock['objects']['syrup']['path'])/'source/src'
sys.path[:0] = [str(T.parents[2]/'src'), str(syrup), str(bundle/'source/src'),
               str(bundle/'editable'), str(O/'syrup_candidate/tests/phase2_floating_pond')]
import numpy as np
import fpond_builders as fb
from masy.movie_capture import TerrainMovieObserver
from maple_syrup.sediment_bed import current_routing_surface_m

start = time.monotonic()
finals = []
for capture in (False, True):
    ev, state, bed, ctx, vertical, owner = fb.make(end_s=4., rain_mm_h=100., max_dt_s=.2)
    obs = None
    if capture:
        obs = TerrainMovieObserver(T/'native_probe_history_LOCAL_ONLY', np.ones((3, 4), bool),
            ctx.geometry, provenance={'source_lock_sha256': '0'*64, 'input_manifest_sha256': '1'*64})
        # This native test has no plants; no synthetic plant physics is introduced.
        obs.biomass = np.zeros((3, 4), dtype=np.float64)
        obs.total_biomass = 0.
        session = NS(_held=lambda extra=0: (extra, extra), policy=NS(admit=lambda *a: None),
            plants=NS(counters=lambda: {'growth_updates': 0}, base=NS(n=0)),
            _anchor=__import__('datetime').datetime(2030, 6, 1), accepted_days=0,
            plan=NS(day_count=8))
        # Publish the actual initial arrays, then let the observer sample active native events.
        obs.history.append(elevation_m=np.asarray(current_routing_surface_m(state.bed, ctx)),
            water_depth_m=state.hydraulic.depth_m,
            soil_water_m=vertical.current_payload(state.hydraulic.soil_water_m).state.water_m.reshape(3,3,4),
            biomass_kg_m2=obs.biomass, metadata=dict(physical_time_s=float(state.t_s),
                phase='initial', nominal_date='2030-06-01', event_id=None, event_elapsed_s=None,
                rain_end_elapsed_s=None, accepted_days=0, growth_updates=0, total_biomass_kg=0.))
        obs(session, 'water_start', state=state, event=ev)
    for target in (1., 2., 3., 4.):
        result = ev.evolve(state, target)
        state = result.state
        assert result.reached_target
        if obs is not None:
            obs(session, 'water_progress', state=state)
    arrays = dict(time=np.asarray(state.t_s), surface=state.hydraulic.depth_m,
        soil=vertical.current_payload(state.hydraulic.soil_water_m).state.water_m,
        elevation=current_routing_surface_m(state.bed, ctx),
        voxel=state.bed.voxel_column.mass_kg,
        active=state.bed.active_layer.mass_kg,
        accepted=np.asarray(state.counters.n_accepted_steps))
    finals.append({k: np.asarray(v).copy() for k,v in arrays.items()})
    if obs is not None:
        obs.history.close()
for key in finals[0]:
    np.testing.assert_array_equal(finals[0][key], finals[1][key], err_msg=key)
receipt = dict(passed=True, native_backend='numpy', simulated_seconds=4.,
    capture_frames=obs.history.count, exact_native_arrays_and_clock_equal=sorted(finals[0]),
    scope='native 3x4 CPU event only; no integrated or GPU qualification implied',
    elapsed_s=time.monotonic()-start,
    probe_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
(T/'native_capture_probe_result.json').write_text(json.dumps(receipt, indent=2)+'\n')
print(json.dumps(receipt), flush=True)
