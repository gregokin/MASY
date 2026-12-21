"""Real native quiet metrics distinguish the two selected maximum depths."""
from pathlib import Path
import sys
import numpy as np
from contract import TASK,publish
from maple_syrup.pond_event import PondCompletionPolicy,PondEvent,PondEventControl
from maple_syrup.rainfall import constant_rainfall
from maple_syrup.experimental_storm import ExperimentalControl
from maple_syrup import native_floating_soil as nfs
from maple_syrup.floating_pond import FloatingPondVertical
from maple_syrup.sediment_physics import plot1_sediment_parameters
import completion_policy as policy

FIXTURES=TASK.parent/'recession_restart_20261218/fixture_sources/tests'
sys.path += [str(FIXTURES/x) for x in ('phase2_floating_pond','phase2_floating_checkpoint','phase2_floating_event_lifecycle')]
import fpond_builders as fb


def main():
    base=PondCompletionPolicy(hold_s=1.,max_depth_change_m=1e-4,max_unit_discharge_m2_s=1e-3,deposit_mobile_at_flow_end=True)
    h=np.zeros((20,30));h[1,1]=150e-6
    surface=fb.ph.plane(ny=20,nx=30,drop=.0001)
    def make(p):
        bed,ctx=fb.ph.make_bed(surface,depth=h,n_voxels=64)
        top=fb.ph.make_topology(bed,fb.ph.east_outlets(*surface.shape),drop=.02)
        owner=nfs.initialize_native_floating_soil(fb.native_bed(bed,ctx),fb.config(),
            initial_relative_saturation=.5,available_bytes_fn=fb.AVAIL)
        vertical=FloatingPondVertical(owner,available_bytes_fn=fb.AVAIL)
        e=PondEvent(ctx,None,plot1_sediment_parameters(xp=np),constant_rainfall(0,1e-6,0),top,
            control=PondEventControl(time=ExperimentalControl(max_dt_s=.2)),policy=p,floating_vertical=vertical)
        return e,e.initial_state(bed,vertical.initial_soil_water()),ctx
    _,_,ctx=make(base)
    policies,record=policy.build(base,np.ones(h.shape,dtype=bool),ctx.geometry,plan_sha256='1'*64)
    a,sa,_=make(policies['water_1']);b,sb,_=make(policies['water_2'])
    x,y=a.evolve(sa,1e-6),b.evolve(sb,1e-6)
    for field in ('depth_m','soil_water_m','qx_m2_s','qy_m2_s'):
        assert np.array_equal(getattr(x.state.hydraulic,field),getattr(y.state.hydraulic,field))
    r100,m100=a.quiet_metrics(x.state);r200,m200=b.quiet_metrics(y.state)
    assert r100 is False and r200 is True,(m100,m200)
    publish(TASK/'native_cpu_verification_LOCAL_ONLY.json',dict(verified=True,
        actual_native_policy=True,native_gate_100um=r100,native_gate_200um=r200,
        identical_evolved_hydraulic_arrays=4,gpu_context_used=False,production_case_executed=False))
    print('actual native CPU gate and unchanged physical evolution verified')


if __name__=='__main__':main()
