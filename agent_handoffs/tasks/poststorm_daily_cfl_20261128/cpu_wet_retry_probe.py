"""Bounded native CPU reproduction; synthetic flat closed pond, no field payloads."""
from pathlib import Path
import json
import os
import sys
import time

T = Path(__file__).resolve().parent
cache = T / 'cpu_cache03/numba'
cache.mkdir(parents=True)
os.environ['NUMBA_CACHE_DIR'] = str(cache)
OLD = T.parent / 'current_triplet_irregular_20261123'
RUN = T.parent / 'moab_240s_rain_20261128/runtime_02'
lock = json.loads((RUN / 'code/triplet_lock.json').read_text())
bundle = Path(json.loads((OLD / 'maple_runtime_02/Root_bundle_receipt_02.json').read_text())['target'])
source = Path(lock['objects']['syrup']['path']) / 'source/src'
tests = OLD / 'syrup_candidate/tests'
sys.path[:0] = [str(source), str(bundle / 'source/src'), str(bundle / 'editable'),
               *[str(tests / name) for name in ('phase2_floating_event_daily_bridge',
                   'phase2_floating_event_lifecycle', 'phase2_floating_daily',
                   'phase2_floating_checkpoint', 'phase2_floating_pond',
                   'phase2_native_floating_soil')]]
import numpy as np
import fpond_builders as fb
from bridge_builders import complete, AVAIL, RUN as RUN_DIGEST
from maple_syrup import floating_event_lifecycle as lc
from maple_syrup import floating_event_daily_bridge as br
from maple_syrup import floating_daily as fd
from maple_syrup import recharge as rc
from maple_syrup import soil_evaporation as se
from maple_syrup.pond_event import PondEvent, PondCompletionPolicy
from maple_syrup.experimental_storm import ExperimentalControl

assert Path(br.__file__).resolve().is_relative_to(source)
start = time.monotonic()
ev0, _, bed, _, _, owner = fb.make(surface=np.full((3, 4), 0.12), depth=0.1,
    closed=True, bottom='closed', saturation=0.9999, rain_mm_h=0.0, end_s=0.1,
    max_dt_s=0.2, policy=PondCompletionPolicy(hold_s=1.0, max_depth_change_m=1e-4,
        max_unit_discharge_m2_s=1e-3, deposit_mobile_at_flow_end=True))
def factory(vertical, topology=None, schedule=None):
    return PondEvent(ev0.context, None, ev0.sediment, ev0.schedule if schedule is None else schedule,
        ev0._initial_topology if topology is None else topology, control=ev0.control,
        policy=ev0.policy, floating_vertical=vertical)
lineage, occurrence, initial = lc.open_floating_event(owner, bed, factory, available_bytes_fn=AVAIL)
handoff = complete(occurrence.event, initial)
boundary = lc.close_occurrence(lineage, occurrence,
    occurrence.event.completion_capability(handoff, handoff.state), handoff.state,
    available_bytes_fn=AVAIL)
opening = br.open_day(lineage, boundary, partition=se.EvaporationPartition(1.25, 0.5, 1.0, 0.125, 0.75),
    run_digest=RUN_DIGEST, available_bytes_fn=AVAIL)
parent = lineage.head
plan = rc.plan_daily_rain(0.0, 0.0, 5.0, run_digest=RUN_DIGEST, ordinal=0)
errors = {}
for retries in (12, 30):
    control = ExperimentalControl(max_dt_s=3600.0, min_dt_s=1/1024,
        max_retries=retries, max_steps=1)
    try:
        br.wet_day_action(opening, plan=plan, pet_terrain_m_s=np.full(12, 3e-8),
            cover=np.full(12, 0.3), event_factory=factory, day_control=control,
            available_bytes_fn=AVAIL)
    except br.BridgeError as error:
        errors[retries] = str(error)
    else:
        raise AssertionError('bounded one-step day unexpectedly completed')
    assert lineage.head is parent and opening.t_s == boundary.t_s
assert 'rejected 13 times' in errors[12] and 'CFL' in errors[12], errors
assert 'max_steps = 1' in errors[30], errors
result = dict(passed=True, scope='synthetic native CPU numerical guard reproduction only',
    original_budget_reproduced=True, native_larger_retry_budget_accepts_first_fragment=True,
    whole_day_refused_at_deliberate_one_step_guard=True, parent_identity_and_clock_unchanged=True,
    errors=errors, elapsed_s=time.monotonic()-start, full_day_qualified=False,
    integrated_case_qualified=False, model_sources_changed=False)
(T / 'cpu_wet_retry_result_LOCAL_ONLY.json').write_text(json.dumps(result, indent=2)+'\n')
print(json.dumps(result), flush=True)
