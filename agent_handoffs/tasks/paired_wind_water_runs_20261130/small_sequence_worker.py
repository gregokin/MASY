"""Actual short synthetic coupling qualification; explicit immutable development snapshot.

Calls the coordinator internals under genuine native source/admission capabilities.
This harness is not the sealed production entrypoint or a scientific experiment.
"""
from pathlib import Path
import dataclasses
import hashlib
import importlib.util
import json
import os
import shutil
import sys
from types import SimpleNamespace

T = Path(__file__).resolve().parent
R = Path(sys.argv[1]).resolve(strict=True)
M = T/'small_sequence_sources_02'
S = T/'footprint_cuda_source_01'
B = T.parent/'current_triplet_irregular_20261123/maple_runtime_02/cache/a8131af38a8619505fa1007d67093f103b92621362c887ba71b7b9963afb52a6'
sys.path[:0] = [str(M), str(S/'src'), str(B/'source/src'), str(B/'editable')]
import numpy as np
import cupy as cp
import yaml
from maple_syrup import native_case_profile as ncp
from maple_syrup.provenance import source_tree_digest
from maple_syrup.subsurface import default_host_available_bytes
from maple.core.backend import to_host
from maple.io.outputs.snapshot import save_state_snapshot
from masy import paired_terrain_runner as runner
from masy.gpu_contract import GpuPolicy

sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
manifests = [(M,json.loads((T/'small_sequence_sources_02_manifest.json').read_text())),
             (S,json.loads((T/'footprint_cuda_source_01_manifest.json').read_text()))]


def check_sources():
    for root, entries in manifests:
        for rel, expected in entries.items():
            assert sha(root/rel) == expected, rel


check_sources()
assert source_tree_digest(S/'src/maple_syrup').digest_sha256 == 'c9b234b776d6a25749d054fdab9bdbd1b1b3aafaae2f5c0ec0672998f04f34e4'
source = ncp.verify_source_profile(B,expected_syrup_digest='c9b234b776d6a25749d054fdab9bdbd1b1b3aafaae2f5c0ec0672998f04f34e4',profile=ncp.TERRAIN_CUDA_PROFILE_NAME)
case = R/'original_case'
(case/'source').mkdir(parents=True)
template = T/'inputs_wind_02_LOCAL_ONLY/case'
cfg = yaml.safe_load((template/'case.yaml').read_text())
cfg['run_name'] = 'masy_synthetic_coupling_qualification'
cfg['geometry'].update(nx=16,ny=8)
cfg['topography'].update(nz=8,extra_top_layers=4)
model = yaml.safe_load((template/'model.yaml').read_text())
model['particle_transport']['max_active_cohorts'] = 8192
row,col = np.mgrid[:8,:16]
valid = np.ones((8,16),bool); valid[3,7]=False;valid[0,0]=False;valid[7,15]=False
surface = np.where(valid,1400.+.002*col+.001*row,-32767.)
base = np.where(valid,1399.5,-32767.)
for name,a in [('surface',surface),('base',base)]:
    with (case/'source'/f'{name}.asc').open('x') as f:
        f.write('ncols 16\nnrows 8\nxllcorner 0\nyllcorner 0\ncellsize .25\nNODATA_value -32767\n')
        np.savetxt(f,a[::-1],fmt='%.17g')
wind = dict(wind_forcing=dict(blocks=[dict(shear_velocity_m_s=.8,direction_deg=d,duration_s=.1) for d in (135.,225.)]))
null = dict(wind_forcing=dict(blocks=[dict(shear_velocity_m_s=0.,direction_deg=d,duration_s=.1) for d in (135.,225.)]))
for name,obj in [('case',cfg),('model',model),('wind',wind)]:
    (case/f'{name}.yaml').write_text(yaml.safe_dump(obj,sort_keys=False))
shutil.copyfile(template/'slope.yaml',case/'slope.yaml')
admission = ncp.admit_package_case(source,case)
c = admission.compiled
policy = GpuPolicy(0,os.environ['CUDA_VISIBLE_DEVICES'],2<<30,2<<30,128<<20,128<<20,
                   default_host_available_bytes,lambda:int(cp.cuda.runtime.memGetInfo()[0]))


def import_helper(name):
    spec=importlib.util.spec_from_file_location(name,M/(name+'.py'))
    module=importlib.util.module_from_spec(spec);sys.modules[name]=module;spec.loader.exec_module(module)
    return module


ai = import_helper('avalanche_initialization')
relax = import_helper('relaxation_cuda')
genesis = relax.relax_cuda(c,ai,policy)
G = R/'genesis';G.mkdir()
save_state_snapshot(genesis.voxel_column,genesis.active_layer,0.,G/'native_state.npz',
    run_name='synthetic coupling qualification',seed=20261130,reason='synthetic CUDA genesis',
    geometry=genesis.geometry,mass_resolution_kg=genesis.mass_resolution_kg,
    threshold_modifier_state=c.threshold_modifier_state,vegetation=c.vegetation,
    sediment_availability=genesis.sediment_availability,water=genesis.water,
    fixed_base=genesis.fixed_base,domain=genesis.domain,inspection_only=True,
    provenance=dict(synthetic_qualification=True,maple_commit=source.maple_commit,
                    maple_package_sha256=source.package_digest))
for name,obj in [('committed_topography',genesis.committed_topography),('sediment_ledger',genesis.sediment_ledger)]:
    np.savez(G/(name+'.npz'),**{f.name:getattr(obj,f.name) for f in dataclasses.fields(obj)})
np.save(G/'initial_available_fraction.npy',genesis.initial_available_fraction,allow_pickle=False)
np.save(G/'elevation_south_first.npy',genesis.world_elevation_m,allow_pickle=False)
gm=dict(schema=runner.GENESIS_SCHEMA,native_cuda_already_committed=True,
    initialization_contract=dict(native_backend='cupy',commit_count=1,native_clock_s=0.,combined_restart=False),
    native_semantics=dict(shape=list(genesis.voxel_column.mass_kg.shape)),
    holders=genesis.record['holders'],synthetic_qualification=True,
    artifacts={p.name:dict(sha256=sha(p),bytes=p.stat().st_size) for p in G.iterdir() if p.is_file()})
(G/'manifest_v2.json').write_text(json.dumps(gm,indent=2)+'\n')
genesis_sha = sha(G/'manifest_v2.json')
del genesis
cp.get_default_memory_pool().free_all_blocks()


class QualificationRuntime:
    """Explicit harness source check, not a forged sealed runtime or native capability."""
    source_profile=source

    def recheck(self):
        check_sources();source.recheck()
        return dict(harness=True,source_profile=source.profile)


facts=dict(device=dict(physical_uuid=policy.physical_uuid),lock_sha256=sha(T/'small_sequence_sources_02_manifest.json'),
           sources=dict(maple=dict(commit=source.maple_commit),syrup=dict(package_sha256=source.syrup_package_digest)),
           development_qualification=True,production_bootstrap_tested=False)
results=[]
for kind,forcing in [('wind',wind),('null',null)]:
    I=R/('inputs_'+kind);I.mkdir()
    for rel in ('case.yaml','model.yaml','slope.yaml','source/surface.asc','source/base.asc'):
        target=I/'case'/rel;target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(case/rel,target)
    for name,obj in [('wind',wind),('null',null)]:
        (I/(name+'.yaml')).write_text(yaml.safe_dump(obj,sort_keys=False))
    shutil.copyfile(I/(kind+'.yaml'),I/'case/wind.yaml')
    shutil.copyfile(case/'processed/regional_slope.npz',I/'reference_regional_slope.npz')
    for name in ('jorn_defaults.json','jorn_soil_reference.json'):
        shutil.copyfile(T/'inputs_wind_02_LOCAL_ONLY'/name,I/name)
    sequence=(T/'inputs_wind_02_LOCAL_ONLY/scenario.csv').read_text().replace('water_duration_s=600','water_duration_s=2').replace('max_event_calls=7200','max_event_calls=120')
    if kind=='null':sequence=sequence.replace(',wind.yaml',',null.yaml')
    (I/'scenario.csv').write_text(sequence)
    manifest=dict(schema=runner.INPUT_SCHEMA,files={str(p.relative_to(I)):sha(p) for p in I.rglob('*') if p.is_file()},
        genesis=dict(directory=str(G),manifest_sha256=genesis_sha),scenario_kind=kind,
        controls=dict(friction_factor=5.),provenance=dict(synthetic_qualification=True,full_user_forcing=False))
    (I/'input_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    out=R/('model_'+kind);out.mkdir()
    args=SimpleNamespace(inputs=str(I),inputs_sha256=sha(I/'input_manifest.json'),failure_diagnostics=True,no_boundary_diagnostics=False)
    run=runner._Run(out,args,facts,QualificationRuntime());run.selected=runner.validate_inputs(I,args.inputs_sha256)
    try:
        code=runner._execute(run,R)
    except BaseException as exc:
        run.failure(exc);raise
    assert code==0
    result=json.loads((out/'result.json').read_text());assert result['complete'] and result['physical_complete']
    results.append(dict(kind=kind,initial_digest=result['initial_full_holder_digest'],accepted_events=len(result['accepted_events']),
        water_ledger=result['water']['native_lifecycle_ledger'],n_wind_blocks=result['counters']['wind_blocks']))
    del run
    cp.get_default_memory_pool().free_all_blocks()
assert results[0]['initial_digest']==results[1]['initial_digest']
check_sources()
(R/'result.json').write_text(json.dumps(dict(passed=True,synthetic=True,full_user_scenarios=False,
    production_bootstrap_tested=False,results=results),indent=2)+'\n')
print(json.dumps(dict(passed=True,synthetic=True,results=results)),flush=True)
