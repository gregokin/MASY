"""Small genuine native policy-gate and lifecycle checks; no scenario/GPU run."""
from pathlib import Path
import importlib.util
import json
import tempfile
import sys

import numpy as np
from maple_syrup.pond_event import PondCompletionPolicy, PondEvent
from maple_syrup.rainfall import constant_rainfall
from maple_syrup import floating_event_lifecycle as lc

TASK = Path(__file__).resolve().parent.parent
FIXTURES = TASK / "fixture_sources/tests"
sys.path += [str(FIXTURES / x) for x in ["phase2_floating_pond", "phase2_floating_checkpoint", "phase2_floating_event_lifecycle"]]
import fpond_builders as fb
import lifecycle_builders as lb

spec = importlib.util.spec_from_file_location("recession_parameter_preflight", TASK / "controls/completion_policy.py")
policy = importlib.util.module_from_spec(spec)
spec.loader.exec_module(policy)
base = PondCompletionPolicy(hold_s=1.0, max_depth_change_m=1e-4,
                           max_unit_discharge_m2_s=1e-3, deposit_mobile_at_flow_end=True)


def main():
    # Genuine, identical native initializations: stopping parameters cannot
    # change the physical fields before completion is requested.
    h = np.zeros((3, 4))
    # Interior cell: isolate the excess-depth criterion without an outlet-flow
    # failure masking it. All discharge limits remain unchanged.
    h[1, 1] = 3e-6
    old_event, old_state, old_bed, context, *_ = fb.make(depth=h, rain_mm_h=0,
        end_s=1e-6, max_dt_s=0.2, policy=base)
    revised, record = policy.build(base, np.ones(h.shape, dtype=bool), context.geometry, plan_sha256="1" * 64)
    new_event, new_state, *_ = fb.make(depth=h, rain_mm_h=0, end_s=1e-6,
        max_dt_s=0.2, policy=revised)
    old_result = old_event.evolve(old_state, 1e-6)
    new_result = new_event.evolve(new_state, 1e-6)
    assert old_result.reached_target and new_result.reached_target
    for name in ["depth_m", "soil_water_m", "qx_m2_s", "qy_m2_s"]:
        assert np.array_equal(getattr(old_result.state.hydraulic, name), getattr(new_result.state.hydraulic, name))
    old_ok, old_metrics = old_event.quiet_metrics(old_result.state)
    new_ok, new_metrics = new_event.quiet_metrics(new_result.state)
    print(json.dumps(dict(old_ok=old_ok, new_ok=new_ok,
        old_metrics=old_metrics, new_metrics=new_metrics), default=repr), flush=True)
    assert old_ok is False and new_ok is True
    assert old_metrics == {**new_metrics, "quiet": old_metrics["quiet"]}

    # Actual lifecycle boundary -> new genuine native event with changed policy.
    with tempfile.TemporaryDirectory(dir=TASK) as temp:
        owner, bed, factory, pref, reference = lb.build(Path(temp), "numpy", False,
            loose=True, mobile_kg=0.0)
        lineage, occurrence, state = lc.open_floating_event(owner, bed, factory, available_bytes_fn=lb.AVAIL)
        handoff = lb.run_to_complete(occurrence.event, state)
        boundary = lc.close_occurrence(lineage, occurrence,
            occurrence.event.completion_capability(handoff, handoff.state), handoff.state,
            available_bytes_fn=lb.AVAIL)
        assert boundary.role == "boundary"
        revised, _ = policy.build(reference.policy,
            np.asarray(boundary.routing[0].active), reference.context.geometry, plan_sha256="1" * 64)
        start = float(boundary.t_s)

        def next_factory(vertical, topology):
            return PondEvent(reference.context, None, reference.sediment,
                constant_rainfall(start, start + 0.01, 0), topology,
                control=reference.control, policy=revised, floating_vertical=vertical)

        occurrence2, state2 = lc.begin_occurrence(lineage, boundary, next_factory, available_bytes_fn=lb.AVAIL)
        assert occurrence2.event.policy.max_depth_m == 1e-4
        assert np.array_equal(np.asarray(state2.hydraulic.depth_m), np.asarray(boundary.surface_depth_m))
        handoff2 = lb.run_to_complete(occurrence2.event, state2)
        final = lc.close_occurrence(lineage, occurrence2,
            occurrence2.event.completion_capability(handoff2, handoff2.state), handoff2.state,
            available_bytes_fn=lb.AVAIL)
        assert final.role == "boundary" and final.ledger["n_occurrences"] == 2
        result = dict(verified=True, gate_changed_as_requested=True,
            identical_hydraulic_arrays_before_completion=4,
            native_policy_changed_between_real_occurrences=True,
            genuine_native_occurrences_completed=2, final_boundary_s=final.t_s,
            native_water_ledger=final.ledger, gpu_execution=False,
            production_scenario_executed=False)
    (TASK / "native_cpu_preflight_LOCAL_ONLY.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({k:v for k,v in result.items() if k != "native_water_ledger"}, indent=2))


if __name__ == "__main__":
    main()
