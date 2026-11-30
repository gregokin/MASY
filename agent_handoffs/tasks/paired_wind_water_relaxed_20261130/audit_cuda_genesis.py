"""Validate the already-saved converged GPU bed on its own backend; no transport or commit."""
from pathlib import Path
import dataclasses
import hashlib
import importlib.util
import json
import sys
from types import SimpleNamespace
import numpy as np

T=Path(__file__).resolve().parent
R=Path(sys.argv[1]).resolve(strict=True)
F=T/'gpu_relaxation_full_01_LOCAL_ONLY';G=F/'genesis'
manifest_path=G/'manifest_v2.json'
if manifest_path.exists():raise FileExistsError('accepted/versioned manifest is immutable; choose a new version')
solve_progress=json.loads((F/'progress.json').read_text())
solve_exit=json.loads((F/'exit.json').read_text())
assert solve_progress['phase']=='native_avalanche_converged' and solve_exit['exit_code']==1
O=T.parent/'current_triplet_irregular_20261123'
B=Path(json.loads((O/'maple_runtime_02/Root_bundle_receipt_02.json').read_text())['target'])
sys.path[:0]=[str(O/'syrup_candidate/src'),str(B/'source/src'),str(B/'editable'),'/home/okin/MASY/src']
import cupy as cp
from maple_syrup import native_case_profile as ncp
from maple.core.backend import to_device_tree,to_host_tree,to_host
from maple.core.types.topographic_commit import CommittedTopographyState,committed_elevation_m
from maple.core.types.sediment_ledger import SedimentLedgerState
from maple.io.outputs.snapshot import load_state_snapshot
from maple.case_tools.compilers.case_compiler import load_compiled_case
from maple.surface.topographic_commit.commit import is_already_committed
from maple.surface.avalanche.solver import avalanche_to_stability
from maple.surface.avalanche.validation import validate_avalanche_result
from maple.surface.voxels._numerics import summation_error_bound_kg
from maple.aeolian.cohorts.capacity import default_available_memory_bytes
from masy.gpu_contract import GpuPolicy,footprint

sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
policy=GpuPolicy(0,'GPU-5c8bd3d4-2885-82c6-a0f0-ad2b7f87b871',3<<30,3<<30,1<<28,1<<28,
    default_available_memory_bytes,lambda:int(cp.cuda.runtime.memGetInfo()[0]))
policy.gate()
source=ncp.verify_source_profile(B,expected_syrup_digest='d20889144c5955ca6ad3b6eb064baedcf66d3958eadea1169266c3be6bdb06b8',profile=ncp.TERRAIN_CUDA_PROFILE_NAME)
c=load_compiled_case(F/'case')
cfg=c.config;g=cfg.geometry;eps=cfg.numerics.mass_resolution_kg;spec=cfg.avalanching
assert c.initial_mobile_state is None and g.surface_edge_policy=='closed'
assert g.boundary_x.kind.value==g.boundary_y.kind.value=='periodic'
assert spec.repose_angle_deg==34. and spec.convergence_angle_tolerance_deg==1e-6 and spec.max_iterations==10000
helper=T/'accepted_source/avalanche_initialization.py'
sp=importlib.util.spec_from_file_location('accepted_relaxation',helper)
ai=importlib.util.module_from_spec(sp);sys.modules[sp.name]=ai;sp.loader.exec_module(ai)

def load_complete():
    s=load_state_snapshot(G/'native_state.npz')
    with np.load(G/'committed_topography.npz',allow_pickle=False) as f:
        committed=CommittedTopographyState(**{k:(float(f[k]) if k=='last_commit_time_s' else int(f[k]) if k=='commit_count' else f[k]) for k in f.files})
    with np.load(G/'sediment_ledger.npz',allow_pickle=False) as f:
        ledger=SedimentLedgerState(**{k:(float(f[k]) if k=='largest_residual_kg' else tuple(int(v) for v in f[k]) if k=='present_processes' else f[k]) for k in f.files})
    return dict(voxel_column=s['voxel_column'],active_layer=s['active_layer'],sediment_availability=s['sediment_availability'],
        committed_topography=committed,sediment_ledger=ledger,water=s['water'],fixed_base=s['fixed_base'],domain=s['domain'])

h=load_complete();digest=ai._digest(h)
ct=h['committed_topography'];c0=c.committed_topography
assert ct.commit_count==1 and float(ct.last_commit_time_s).hex()==(0.).hex()
assert np.array_equal(ct.reference_elevation_m.view(np.uint64),c0.reference_elevation_m.view(np.uint64))
assert h['fixed_base'].sha256==c.fixed_base.sha256 and h['domain'].sha256==c.domain.sha256
cpu_ok=is_already_committed(h['sediment_ledger'],ct,h['voxel_column'],h['active_layer'],g,eps,0.)
budget,_=ai.relaxation_host_budget_bytes(c);payload=footprint(h)[0]
policy.admit(4*payload+(32<<20),budget+2*payload+(32<<20),'cold native CUDA genesis read-back')
d=to_device_tree(h,cp)
assert is_already_committed(d['sediment_ledger'],d['committed_topography'],d['voxel_column'],d['active_layer'],g,eps,0.),'native CUDA already-committed predicate must pass unchanged'
fraction=np.load(G/'initial_available_fraction.npy',allow_pickle=False)
check=avalanche_to_stability(d['voxel_column'],d['active_layer'],g,spec,eps,
    sediment_availability=d['sediment_availability'],initial_available_fraction=cp.asarray(fraction),
    fixed_base=d['fixed_base'],domain=d['domain'])
validate_avalanche_result(check,d['voxel_column'],d['active_layer'],g,eps)
assert check.converged and not check.stalled and check.iterations==0
assert check.new_voxel_column is d['voxel_column'] and check.new_active_layer is d['active_layer']
assert ai._digest(to_host_tree(d))==digest,'cold GPU transfer/validation must preserve every saved holder'
# A second, independent read and placement proves both experiments can clone the same bed.
h2=load_complete();assert ai._digest(h2)==digest
d2=to_device_tree(h2,cp)
for (_,a),(_,b) in zip(ai._array_leaves(d,'state'),ai._array_leaves(d2,'state'),strict=True):
    assert not cp.shares_memory(a,b)
assert is_already_committed(d2['sediment_ledger'],d2['committed_topography'],d2['voxel_column'],d2['active_layer'],g,eps,0.)
assert ai._digest(to_host_tree(d2))==digest
cpu_diff=h['voxel_column'].mass_kg.sum(axis=2)-h['committed_topography'].committed_voxel_mass_by_class_kg
before=c.voxel_column.mass_kg.sum((0,1,2))+c.active_layer.mass_kg.sum((0,1))
after=to_host(d['voxel_column'].mass_kg.sum((0,1,2))+d['active_layer'].mass_kg.sum((0,1)))
bound=float(summation_error_bound_kg(2*g.nx*g.ny*(h['voxel_column'].mass_kg.shape[2]+1),max(float(np.abs(before).sum()),float(np.abs(after).sum()))))
assert np.isfinite(after).all() and np.all(np.abs(after-before)<=bound)
names=('converged','stalled','iterations','initial_max_slope_angle_deg','final_max_slope_angle_deg',
    'max_excess_angle_deg_before','max_excess_angle_deg_after','gross_moved_by_class_kg','global_net_by_class_kg',
    'numerical_residual_by_class_kg','numerical_residual_scalar_kg','boundary_wrap_activity_kg','repose_angle_deg',
    'convergence_angle_tolerance_deg','fixed_base_sha256','base_governed_pair_count','base_governed_max_angle_deg',
    'movable_max_unstable_angle_deg_after','resolvable_supply_threshold_kg','retained_unresolvable_source_cell_count',
    'retained_unresolvable_supply_by_class_kg','retained_unresolvable_max_angle_deg')
verification=ai._solver_scalars(SimpleNamespace(**to_host_tree({k:getattr(check,k) for k in names})))
z=np.load(G/'elevation_south_first.npy',allow_pickle=False)
assert np.array_equal(z.view(np.uint64),committed_elevation_m(h['committed_topography']).view(np.uint64))
assert np.array_equal(z.view(np.uint64),to_host(committed_elevation_m(d['committed_topography'])).view(np.uint64))
dem=Path('/home/okin/MAPLE/cases/moab_stream3_march2018/processed/resampled_025m_artifact_repair_v1/dem_025m_filled.tif')
assert sha(dem)=='f30957074267c5df1df2dc2b73ab2d95def3d77113f1a13d240bc8bbc6a992e0'
source.recheck()
record=dict(schema='masy.native_cuda_relaxed_genesis.v1',
    convergence=dict(converged=True,published_state_verification=verification,committed_solve_iterations=None,
        evidence='Native production callback returned and device recheck passed before serialization; cold native CUDA read-back passes unchanged already-committed predicate and zero-iteration stability check.'),
    actual_source=dict(maple_commit=source.maple_commit,maple_package_sha256=source.package_digest,bundle=str(B)),
    native_semantics=dict(avalanching=dataclasses.asdict(spec),surface_edge_policy=g.surface_edge_policy,
        boundary_x=g.boundary_x.kind.value,boundary_y=g.boundary_y.kind.value,shape=list(h['voxel_column'].mass_kg.shape)),
    holders=dict(source_preservation_asserted_in_solve=True,relaxed_digest_sha256=digest),full_native_roundtrip_digest=digest,
    native_cuda_already_committed=True,two_identical_independent_gpu_clones=True,
    cpu_native_already_committed=bool(cpu_ok),cpu_inventory_reduction_difference=dict(
        count=int(np.count_nonzero(cpu_diff)),max_abs_kg=float(np.abs(cpu_diff).max()),
        disposition='Preserve native GPU baselines exactly. Validate and run on CUDA; no CPU baseline rewrite or tolerance waiver.'),
    initialization_contract=dict(native_backend='cupy',commit_count=1,native_clock_s=0.,
        reference_surface='original compiled surface; relaxation is native elevation_offset',
        combined_restart=False,cpu_continuation_qualified=False),
    inventory=dict(before_hex=ai._hexes(before),after_hex=ai._hexes(after),native_bound_kg=bound),
    input_dem=dict(path=str(dem),sha256=sha(dem)),preprocessing_backend='cupy',physical_uuid=policy.physical_uuid,
    runtime=dict(cupy_version=cp.__version__,cuda_runtime_version=int(cp.cuda.runtime.runtimeGetVersion()),
        cuda_driver_version=int(cp.cuda.runtime.driverGetVersion()),python_version=sys.version),
    source_run=dict(exit_code=json.loads((F/'exit.json').read_text())['exit_code'],
        native_solve_elapsed_s=solve_progress['elapsed_s'],phase_verified=solve_progress['phase'],
        post_save_failure='CPU already-committed bitwise reduction predicate was inapplicable to exact native GPU baselines',
        launch_sha256=sha(F/'launch.json'),stderr_sha256=sha(F/'stderr_LOCAL_ONLY.log')),
    artifacts={name:dict(sha256=sha(G/name),bytes=(G/name).stat().st_size) for name in (
        'native_state.npz','committed_topography.npz','sediment_ledger.npz',
        'initial_available_fraction.npy','elevation_south_first.npy')},
    scenario_runs_launched=False,awaiting_SYRUP_commit=True)
with manifest_path.open('x') as f:f.write(json.dumps(record,indent=2,allow_nan=False)+'\n')
summary=dict(passed=True,native_cuda_already_committed=True,stable_without_motion=True,
    two_identical_independent_gpu_clones=True,full_native_roundtrip_digest=digest,
    manifest=str(manifest_path),manifest_sha256=sha(manifest_path),
    cpu_inventory_difference=record['cpu_inventory_reduction_difference'],inventory=record['inventory'])
(R/'result.json').write_text(json.dumps(summary,indent=2)+'\n');print(json.dumps(summary),flush=True)
