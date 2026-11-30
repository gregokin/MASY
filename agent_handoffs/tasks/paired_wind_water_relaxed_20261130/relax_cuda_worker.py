"""One user-authorized native CUDA preprocessing solve, no coupled run."""
from pathlib import Path
import dataclasses
import hashlib
import importlib.util
import json
import os
import shutil
import sys
import time

import numpy as np
import tifffile
import yaml

T=Path(__file__).resolve().parent
R=Path(sys.argv[1]).resolve(strict=True)
O=T.parent/'current_triplet_irregular_20261123'
B=Path(json.loads((O/'maple_runtime_02/Root_bundle_receipt_02.json').read_text())['target'])
sys.path[:0]=[str(O/'syrup_candidate/src'),str(B/'source/src'),str(B/'editable'),'/home/okin/MASY/src']
import cupy as cp
from masy.gpu_contract import GpuPolicy
from maple.aeolian.cohorts.capacity import default_available_memory_bytes
policy=GpuPolicy(0,'GPU-5c8bd3d4-2885-82c6-a0f0-ad2b7f87b871',3<<30,3<<30,1<<28,1<<28,default_available_memory_bytes,lambda:int(cp.cuda.runtime.memGetInfo()[0]))
policy.gate()
from maple_syrup import native_case_profile as ncp
from maple.core.types.topographic_commit import CommittedTopographyState
from maple.core.types.sediment_ledger import SedimentLedgerState
from maple.io.outputs.snapshot import save_state_snapshot,load_state_snapshot

helper=T/'accepted_source/avalanche_initialization.py'
spec=importlib.util.spec_from_file_location('relaxation_source',helper)
ai=importlib.util.module_from_spec(spec);sys.modules[spec.name]=ai;spec.loader.exec_module(ai)
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
stamp=lambda:time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())
def progress(phase,**data):
    raw=dict(utc=stamp(),phase=phase,**data)
    (R/'progress.json').write_text(json.dumps(raw,indent=2)+'\n')
    print(json.dumps(raw),flush=True)

progress('native_source_check')
source=ncp.verify_source_profile(B,expected_syrup_digest='d20889144c5955ca6ad3b6eb064baedcf66d3958eadea1169266c3be6bdb06b8',profile=ncp.TERRAIN_CUDA_PROFILE_NAME)
small='--small' in sys.argv
case_input=(T/'relaxation_check_02_LOCAL_ONLY/case' if small else T/'inputs_LOCAL_ONLY/initial_case')
(R/'case').mkdir()
for name in ('case.yaml','model.yaml','wind.yaml','slope.yaml'):shutil.copyfile(case_input/name,R/'case'/name)
shutil.copytree(case_input/'source',R/'case/source')
p=R/'case/model.yaml';m=yaml.safe_load(p.read_text());m['execution']={'backend':'cupy','device_id':0}
p.write_text(yaml.safe_dump(m,sort_keys=False))
from maple.experiment.orchestrator import compile_case_package
_,c=compile_case_package(R/'case')
source.recheck()
DEM=Path('/home/okin/MAPLE/cases/moab_stream3_march2018/processed/resampled_025m_artifact_repair_v1/dem_025m_filled.tif')
assert sha(DEM)=='f30957074267c5df1df2dc2b73ab2d95def3d77113f1a13d240bc8bbc6a992e0'
if small:
    DEM=R/'case/source/surface.asc';original=np.loadtxt(DEM,skiprows=6)
else:
    original=tifffile.imread(DEM)
valid=original!=-32767
from maple.core.types.topographic_commit import committed_elevation_m
initial=committed_elevation_m(c.committed_topography)
assert np.array_equal(c.domain.valid_mask,np.flipud(valid))
assert np.array_equal(initial[c.domain.valid_mask],np.flipud(original)[c.domain.valid_mask])
progress('native_avalanche_solve',shape=list(valid.shape),valid_cells=int(valid.sum()),
    backend='cupy',physical_uuid=policy.physical_uuid,maple_commit=source.maple_commit,helper_sha256=sha(helper),
    budget=ai.relaxation_host_budget_bytes(c)[0],native_max_iterations=c.config.avalanching.max_iterations)
started=time.monotonic()
try:
    gpu_spec=importlib.util.spec_from_file_location('native_relaxation_cuda',T/'relaxation_cuda.py')
    gpu=importlib.util.module_from_spec(gpu_spec);sys.modules[gpu_spec.name]=gpu;gpu_spec.loader.exec_module(gpu)
    relaxed=gpu.relax_cuda(c,ai,policy)
except BaseException as exc:
    from maple.surface.avalanche.callback import AvalancheNonconvergenceError
    diagnostics=getattr(exc,'diagnostics',None)
    if isinstance(exc,AvalancheNonconvergenceError):
        from maple.core.backend import to_host
        q=exc.result
        diagnostics={k:getattr(q,k) for k in ('converged','stalled','iterations',
            'initial_max_slope_angle_deg','final_max_slope_angle_deg','max_excess_angle_deg_before',
            'max_excess_angle_deg_after','boundary_wrap_activity_kg','numerical_residual_scalar_kg',
            'base_governed_pair_count','retained_unresolvable_source_cell_count')}
        for k,v in diagnostics.items():
            diagnostics[k]=(bool(v) if k in ('converged','stalled') else int(v) if k in (
                'iterations','base_governed_pair_count','retained_unresolvable_source_cell_count') else float(v))
        for k in ('source_removed_by_class_kg','destination_added_by_class_kg','gross_moved_by_class_kg',
            'global_net_by_class_kg','numerical_residual_by_class_kg','retained_unresolvable_supply_by_class_kg'):
            v=getattr(q,k);diagnostics[k]=None if v is None else to_host(v).tolist()
    (R/'native_failure.json').write_text(json.dumps(dict(code=getattr(exc,'code',type(exc).__name__),
        message=str(exc),diagnostics=diagnostics,elapsed_s=time.monotonic()-started),indent=2)+'\n')
    raise
progress('native_avalanche_converged',elapsed_s=time.monotonic()-started)
# Native writer preserves exact voxel/active/availability/water/base/footprint.
# Native compiler separately writes committed state and ledger; retain those too.
G=R/'genesis';G.mkdir()
save_state_snapshot(relaxed.voxel_column,relaxed.active_layer,0.,G/'native_state.npz',
    run_name='masy_moab_repaired_200um_avalanche_relaxed',seed=20261130,
    reason='shared avalanche-relaxed genesis; preprocessing only; not combined-model restart',
    geometry=relaxed.geometry,mass_resolution_kg=relaxed.mass_resolution_kg,
    threshold_modifier_state=c.threshold_modifier_state,vegetation=c.vegetation,
    sediment_availability=relaxed.sediment_availability,water=relaxed.water,
    fixed_base=relaxed.fixed_base,domain=relaxed.domain,inspection_only=True,
    provenance=dict(maple_commit=source.maple_commit,maple_package_sha256=source.package_digest,
        input_dem_sha256=sha(DEM),helper_sha256=sha(helper)))
for name,holder in [('committed_topography',relaxed.committed_topography),('sediment_ledger',relaxed.sediment_ledger)]:
    np.savez(G/f'{name}.npz',**{f.name:getattr(holder,f.name) for f in dataclasses.fields(holder)})
np.save(G/'initial_available_fraction.npy',relaxed.initial_available_fraction,allow_pickle=False)
np.save(G/'elevation_south_first.npy',relaxed.world_elevation_m,allow_pickle=False)
# Read the native payload back and prove the COMPLETE eight-holder state, not just elevation.
restored=load_state_snapshot(G/'native_state.npz')
with np.load(G/'committed_topography.npz',allow_pickle=False) as f:
    committed=CommittedTopographyState(**{k:(float(f[k]) if k=='last_commit_time_s' else int(f[k]) if k=='commit_count' else f[k]) for k in f.files})
with np.load(G/'sediment_ledger.npz',allow_pickle=False) as f:
    ledger=SedimentLedgerState(**{k:(float(f[k]) if k=='largest_residual_kg' else tuple(int(x) for x in f[k]) if k=='present_processes' else f[k]) for k in f.files})
loaded=dict(voxel_column=restored['voxel_column'],active_layer=restored['active_layer'],
    sediment_availability=restored['sediment_availability'],committed_topography=committed,
    sediment_ledger=ledger,water=restored['water'],fixed_base=restored['fixed_base'],domain=restored['domain'])
digest=ai._digest(loaded)
assert digest==relaxed.record['holders']['relaxed_digest_sha256'], 'complete native genesis did not round-trip exactly'
from maple.surface.topographic_commit.commit import is_already_committed
from maple.core.backend import to_device_tree,to_host_tree
device_readback=to_device_tree(loaded,cp)
assert is_already_committed(device_readback['sediment_ledger'],device_readback['committed_topography'],
    device_readback['voxel_column'],device_readback['active_layer'],relaxed.geometry,relaxed.mass_resolution_kg,0.)
assert ai._digest(to_host_tree(device_readback))==digest
assert np.array_equal(np.load(G/'initial_available_fraction.npy',allow_pickle=False),relaxed.initial_available_fraction)
source.recheck()
assert c.initial_mobile_state is None
record=dict(relaxed.record)
record.update(actual_source=dict(maple_commit=source.maple_commit,maple_package_sha256=source.package_digest,
    bundle=str(B)),input_dem=dict(path=str(DEM),sha256=sha(DEM)),
    full_native_roundtrip_digest=digest,preprocessing_backend='cupy',physical_uuid=policy.physical_uuid,
    solve_elapsed_s=time.monotonic()-started,scenario_runs_launched=False,
    initialization_contract=dict(native_backend='cupy',native_cuda_already_committed=True,
        commit_count=1,native_clock_s=0.,combined_restart=False,cpu_continuation_qualified=False),
    original_unchanged=True,awaiting_SYRUP_commit=True,
    artifacts={p.name:dict(sha256=sha(p),bytes=p.stat().st_size) for p in sorted(G.iterdir()) if p.is_file()})
(G/'manifest.json').write_text(json.dumps(record,indent=2)+'\n')
progress('genesis_saved_and_verified',manifest=str(G/'manifest.json'),manifest_sha256=sha(G/'manifest.json'),
    complete_native_roundtrip_digest=digest)
