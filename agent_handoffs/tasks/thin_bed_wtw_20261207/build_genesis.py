"""Native zero-clock GPU initialization of the new 5 cm bed, using accepted helpers.

The fixed base is immutable; native avalanche stability must require no change
to the authored initial surface. No water owner, rain, E/T or growth is run.
"""
from pathlib import Path
import argparse,dataclasses,hashlib,importlib.util,json,os,shutil,sys,time

T=Path(__file__).resolve().parent
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return h.hexdigest()
def pinned_module(name,ref):
    p=Path(ref['path']);assert sha(p)==ref['sha256']
    spec=importlib.util.spec_from_file_location(name,p);m=importlib.util.module_from_spec(spec);sys.modules[name]=m;spec.loader.exec_module(m);return m
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--spec',required=True);ap.add_argument('--spec-sha256',required=True);a=ap.parse_args()
    spec_path=Path(a.spec);assert spec_path.stat().st_size<=1<<20 and sha(spec_path)==a.spec_sha256;s=json.loads(spec_path.read_text())
    assert s['schema']=='masy.thin_bed_genesis_spec.v1'
    R=Path(s['output']);R.mkdir(exist_ok=False)
    def progress(phase,**kw):
        v=dict(phase=phase,utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),**kw)
        (R/'progress_LOCAL_ONLY.json').write_text(json.dumps(v,indent=2)+'\n');print(json.dumps(v),flush=True)
    ref=s['lock'];assert sha(ref['path'])==ref['sha256'];lock=json.loads(Path(ref['path']).read_text())
    assert lock['qualification']['device']['physical_uuid']==s['gpu_uuid']==os.environ['CUDA_VISIBLE_DEVICES']
    source=Path(lock['objects']['masy']['path'])/'source'
    for name,size,digest,*_ in lock['qualification']['sources']['masy']['files']:
        p=source/name;assert not p.is_symlink() and not p.stat().st_mode&0o222 and p.stat().st_size==size and sha(p)==digest
    sys.path.insert(0,str(source/'src'))
    from masy import triplet_current_terrain_runtime as runtime,triplet_lock
    runtime.verify(ref['path'],expected_sha256=ref['sha256']);sys.path[:0]=triplet_lock.import_prefix(lock)
    # Match public runtime cache ownership before importing the device backend.
    env=runtime.bootstrap_spec(ref['path'],expected_sha256=ref['sha256'],run_dir=str(R),entrypoint='masy.paired_current_runner:main',argv=[])['env']
    for key in ['CUPY_CACHE_DIR','CUDA_CACHE_PATH','NUMBA_CACHE_DIR','TMPDIR','XDG_CACHE_HOME','MPLCONFIGDIR']:
        if key in env:Path(env[key]).mkdir(parents=True,exist_ok=True);os.environ[key]=env[key]
    import numpy as np
    from masy.gpu_contract import GpuPolicy,footprint
    from maple_syrup import native_case_profile as ncp
    bundle=Path(lock['qualification']['maple_bundle']['target'])
    native_source=ncp.verify_source_profile(bundle,expected_syrup_digest=lock['qualification']['sources']['syrup']['package_sha256'],profile=lock['qualification']['native_profile'])
    import cupy as cp
    from maple.aeolian.cohorts.capacity import default_available_memory_bytes
    policy=GpuPolicy(0,s['gpu_uuid'],3<<30,3<<30,1<<28,1<<28,default_available_memory_bytes,lambda:int(cp.cuda.runtime.memGetInfo()[0]));policy.gate()
    C=Path(s['case_directory']);assert sha(C/'landscape_manifest.json')==s['landscape_manifest_sha256']
    scene=json.loads((C/'landscape_manifest.json').read_text());(R/'case/source').mkdir(parents=True)
    authored=['case.yaml','model.yaml','wind.yaml','slope.yaml','source/base.asc','source/surface.asc']
    for rel in authored:
        assert sha(C/rel)==scene['authored_artifacts'][rel]['sha256'];shutil.copyfile(C/rel,R/'case'/rel)
    admission=ncp.admit_package_case(native_source,R/'case');c=admission.compiled;g=c.config.geometry
    assert c.fixed_base.sha256==scene['fixed_base_sha256'] and c.domain.sha256==scene['domain_sha256']
    ai=pinned_module('accepted_avalanche_initializer',s['initialization_helper'])
    gpu=pinned_module('accepted_cuda_relaxation',s['cuda_helper'])
    from maple.core.types.topographic_commit import committed_elevation_m,CommittedTopographyState
    from maple.core.types.sediment_ledger import SedimentLedgerState
    from maple.core.backend import to_device_tree,to_host_tree
    original_world=np.array(committed_elevation_m(c.committed_topography),copy=True);mask=c.domain.valid_mask
    progress('native_zero_clock_commit',shape=list(mask.shape),active_cells=int(mask.sum()),physical_uuid=s['gpu_uuid'])
    start=time.monotonic();relaxed=gpu.relax_cuda(c,ai,policy)
    if not np.array_equal(relaxed.world_elevation_m[mask].view(np.uint64),original_world[mask].view(np.uint64)):
        raise ValueError('native initialization moved the authored 5cm surface; preserve attempt, do not launch')
    assert relaxed.fixed_base.sha256==scene['fixed_base_sha256']
    from maple.io.outputs.snapshot import save_state_snapshot,load_state_snapshot
    G=R/'genesis';G.mkdir()
    save_state_snapshot(relaxed.voxel_column,relaxed.active_layer,0.,G/'native_state.npz',run_name='masy_thin_fixed_bed_genesis',seed=20261207,
        reason='native zero-clock unchanged-surface initial bed; not combined restart',geometry=relaxed.geometry,mass_resolution_kg=relaxed.mass_resolution_kg,
        threshold_modifier_state=c.threshold_modifier_state,vegetation=c.vegetation,sediment_availability=relaxed.sediment_availability,water=relaxed.water,
        fixed_base=relaxed.fixed_base,domain=relaxed.domain,inspection_only=True,
        provenance=dict(maple_commit=native_source.maple_commit,maple_package_sha256=native_source.package_digest,landscape_manifest_sha256=s['landscape_manifest_sha256']))
    for name,holder in [('committed_topography',relaxed.committed_topography),('sediment_ledger',relaxed.sediment_ledger)]:
        np.savez(G/(name+'.npz'),**{f.name:getattr(holder,f.name) for f in dataclasses.fields(holder)})
    np.save(G/'initial_available_fraction.npy',relaxed.initial_available_fraction,allow_pickle=False)
    np.save(G/'elevation_south_first.npy',relaxed.world_elevation_m,allow_pickle=False)
    snapshot=load_state_snapshot(G/'native_state.npz')
    with np.load(G/'committed_topography.npz',allow_pickle=False) as f:committed=CommittedTopographyState(**{k:float(f[k]) if k=='last_commit_time_s' else int(f[k]) if k=='commit_count' else f[k] for k in f.files})
    with np.load(G/'sediment_ledger.npz',allow_pickle=False) as f:ledger=SedimentLedgerState(**{k:float(f[k]) if k=='largest_residual_kg' else tuple(int(x) for x in f[k]) if k=='present_processes' else f[k] for k in f.files})
    holders={n:snapshot[n] for n in ['voxel_column','active_layer','sediment_availability','water','fixed_base','domain']};holders.update(committed_topography=committed,sediment_ledger=ledger)
    assert ai._digest(holders)==relaxed.record['holders']['relaxed_digest_sha256']
    from maple.surface.topographic_commit.commit import is_already_committed
    clones=[];payload=footprint(holders)[0];policy.admit(4*payload+(32<<20),4*payload+(32<<20),'cold initial bed roundtrip/clones')
    for _ in range(2):
        d=to_device_tree(holders,cp);assert is_already_committed(d['sediment_ledger'],d['committed_topography'],d['voxel_column'],d['active_layer'],g,relaxed.mass_resolution_kg,0.)
        assert ai._digest(to_host_tree(d))==ai._digest(holders);clones.append(d)
    assert clones[0]['voxel_column'].mass_kg.data.ptr!=clones[1]['voxel_column'].mass_kg.data.ptr
    depth=(holders['voxel_column'].mass_kg.sum(axis=(2,3))+holders['active_layer'].mass_kg.sum(axis=2))/(g.bulk_density_kg_m3*g.dx_m*g.dy_m)
    assert np.max(np.abs(depth[mask]-.05))<=scene['native_depth_fp_tolerance_m']
    record=dict(relaxed.record);record.update(schema='masy.native_cuda_relaxed_genesis.v1',native_cuda_already_committed=True,two_identical_independent_gpu_clones=True,
        full_native_roundtrip_digest=ai._digest(holders),initialization_contract=dict(native_backend='cupy',native_cuda_already_committed=True,commit_count=1,native_clock_s=0.,combined_restart=False),
        physical_uuid=s['gpu_uuid'],fixed_bed_unchanged=True,authored_surface_unchanged=True,sediment_thickness_m=.05,
        actual_source=dict(maple_commit=native_source.maple_commit,maple_package_sha256=native_source.package_digest,bundle=str(bundle)),
        initialization_wall_s=time.monotonic()-start,scenario_runs_launched=False,
        artifacts={p.name:dict(sha256=sha(p),bytes=p.stat().st_size) for p in sorted(G.iterdir()) if p.is_file()})
    native_source.recheck();runtime.verify(ref['path'],expected_sha256=ref['sha256'])
    with (G/'manifest_v2.json').open('x') as f:json.dump(record,f,indent=2);f.write('\n')
    progress('native_genesis_saved',manifest=str(G/'manifest_v2.json'),manifest_sha256=sha(G/'manifest_v2.json'),unchanged_surface=True,physical_time_s=0.)

if __name__=='__main__':main()
