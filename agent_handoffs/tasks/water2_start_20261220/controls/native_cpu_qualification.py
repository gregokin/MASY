"""Genuine small native gate/lifecycle checks; neither a GPU nor production case."""
from pathlib import Path
import importlib.util
import json
import sys
import tempfile
import numpy as np
from maple_syrup.pond_event import PondCompletionPolicy,PondEvent
from maple_syrup.rainfall import constant_rainfall
from maple_syrup import floating_event_lifecycle as lc
from contract import TASK,OLD,OLD_PLAN,publish
import completion_policy as new

FIXTURES=OLD/'fixture_sources/tests'
sys.path += [str(FIXTURES/x) for x in ['phase2_floating_pond','phase2_floating_checkpoint','phase2_floating_event_lifecycle']]
import fpond_builders as fb
import lifecycle_builders as lb


def main():
    old=new.legacy_module()
    base=PondCompletionPolicy(hold_s=1.,max_depth_change_m=1e-4,
        max_unit_discharge_m2_s=1e-3,deposit_mobile_at_flow_end=True)
    # One 150um excess cell among 600 cells has a mean of 0.25um,
    # below the unchanged 0.333um rule. Only the100vs200um max should differ.
    h=np.zeros((20,30));h[1,1]=150e-6
    surface=fb.ph.plane(ny=20,nx=30,drop=.0001)
    def make(policy):
        # The standard tiny fixture defaults to a30cm voxel column, whose
        # internally generated probe slope cannot fit this600cell shape.
        # Select its existing64voxel constructor option; all owners and calls
        # below remain actual native implementations, with no mocks.
        from maple_syrup import native_floating_soil as nfs
        from maple_syrup.floating_pond import FloatingPondVertical
        from maple_syrup.pond_event import PondEventControl
        from maple_syrup.experimental_storm import ExperimentalControl
        from maple_syrup.sediment_physics import plot1_sediment_parameters
        bed,ctx=fb.ph.make_bed(surface,depth=h,n_voxels=64)
        topology=fb.ph.make_topology(bed,fb.ph.east_outlets(*surface.shape),drop=.02)
        owner=nfs.initialize_native_floating_soil(fb.native_bed(bed,ctx),fb.config(),
            initial_relative_saturation=.5,available_bytes_fn=fb.AVAIL)
        vertical=FloatingPondVertical(owner,available_bytes_fn=fb.AVAIL)
        event=PondEvent(ctx,None,plot1_sediment_parameters(xp=np),constant_rainfall(0,1e-6,0),topology,
            control=PondEventControl(time=ExperimentalControl(max_dt_s=.2)),policy=policy,floating_vertical=vertical)
        return event,event.initial_state(bed,vertical.initial_soil_water()),ctx
    proto,_,context=make(base)
    p100,record=old.build(base,np.ones(h.shape,dtype=bool),context.geometry,plan_sha256=OLD_PLAN)
    p200,revision=new.build(base,np.ones(h.shape,dtype=bool),context.geometry,prefix_revision=record,plan_sha256='1'*64)
    a,sa,_=make(p100)
    b,sb,_=make(p200)
    ra,rb=a.evolve(sa,1e-6),b.evolve(sb,1e-6)
    assert ra.reached_target and rb.reached_target
    for name in ['depth_m','soil_water_m','qx_m2_s','qy_m2_s']:
        assert np.array_equal(getattr(ra.state.hydraulic,name),getattr(rb.state.hydraulic,name))
    ok100,m100=a.quiet_metrics(ra.state);ok200,m200=b.quiet_metrics(rb.state)
    assert not ok100 and ok200,(m100,m200)
    with tempfile.TemporaryDirectory(dir=TASK) as t:
        owner,bed,factory,pref,reference=lb.build(Path(t),'numpy',False,loose=True,mobile_kg=0.)
        lineage,occ,state=lc.open_floating_event(owner,bed,factory,available_bytes_fn=lb.AVAIL)
        h1=lb.run_to_complete(occ.event,state)
        boundary=lc.close_occurrence(lineage,occ,occ.event.completion_capability(h1,h1.state),h1.state,available_bytes_fn=lb.AVAIL)
        mask=np.asarray(boundary.routing[0].active)
        _,prefix=old.build(reference.policy,mask,reference.context.geometry,plan_sha256=OLD_PLAN)
        policy,_=new.build(reference.policy,mask,reference.context.geometry,prefix_revision=prefix,plan_sha256='1'*64)
        start=float(boundary.t_s)
        def next_factory(vertical,topology):
            return PondEvent(reference.context,None,reference.sediment,constant_rainfall(start,start+.01,0),topology,
                control=reference.control,policy=policy,floating_vertical=vertical)
        occ2,state2=lc.begin_occurrence(lineage,boundary,next_factory,available_bytes_fn=lb.AVAIL)
        assert occ2.event.policy.max_depth_m==2e-4
        assert np.array_equal(state2.hydraulic.depth_m,boundary.surface_depth_m)
        h2=lb.run_to_complete(occ2.event,state2)
        final=lc.close_occurrence(lineage,occ2,occ2.event.completion_capability(h2,h2.state),h2.state,available_bytes_fn=lb.AVAIL)
        assert final.role=='boundary' and final.ledger['n_occurrences']==2
        record=dict(verified=True,gate_100um_ready=ok100,gate_200um_ready=ok200,
            identical_hydraulic_arrays_before_completion=4,genuine_native_occurrences_completed=2,
            actual_next_occurrence_maximum_m=policy.max_depth_m,all_water_ledger=dict(final.ledger),
            gpu_context=False,production_case_executed=False,full_domain_boundary_proof_still_required=True)
        publish(TASK/'native_cpu_qualification_LOCAL_ONLY.json',record)
    print('genuine native CPU policy/lifecycle checks passed')


if __name__=='__main__':main()
