"""Cold one-GPU avalanche preprocessing; every physical operation is native MAPLE."""
import dataclasses
from types import SimpleNamespace
import numpy as np


def relax_cuda(compiled, ai, policy):
    from maple.core.backend import to_device_tree,to_host_tree,to_host,any_true
    from maple.core.parameters.case_initialization import resolve_initial_available_fraction_array
    from maple.surface.avalanche.callback import make_availability_aware_avalanche_callback
    from maple.surface.avalanche.solver import avalanche_to_stability
    from maple.surface.avalanche.validation import validate_avalanche_result
    from maple.surface.availability.validation import check_sediment_availability_state
    from maple.surface.topographic_commit.commit import force_commit_before_checkpoint,is_already_committed
    from maple.core.types.topographic_commit import committed_elevation_m
    from maple.surface.voxels._numerics import summation_error_bound_kg
    from maple.case_tools.compilers.case_compiler import CompiledCase
    from maple.case_tools.validators.domain_footprint import check_domain_inventory
    from maple.core.types.domain import validate_domain_state
    from maple.core.types.fixed_base import validate_fixed_base_state
    from masy.gpu_contract import footprint,device_leaves

    if type(compiled) is not CompiledCase or compiled.initial_mobile_state is not None:
        raise ValueError('fresh genuine native unseeded compiled case required')
    cfg=compiled.config;g=cfg.geometry;spec=cfg.avalanching;eps=cfg.numerics.mass_resolution_kg
    if (g.surface_edge_policy!='closed' or not spec.enabled or spec.repose_angle_deg!=34.
            or spec.convergence_angle_tolerance_deg!=1e-6 or spec.max_iterations!=10000
            or compiled.domain is None or compiled.fixed_base is None
            or g.boundary_x.kind.value!='periodic' or g.boundary_y.kind.value!='periodic'):
        raise ValueError('only the explicitly requested periodic-air/closed-gravity native terrain profile is admitted')
    if compiled.committed_topography.commit_count!=0 or compiled.committed_topography.last_commit_time_s!=0.:
        raise ValueError('preprocessing must begin with the original native compiled bed at time zero')
    if not is_already_committed(compiled.sediment_ledger,compiled.committed_topography,
        compiled.voxel_column,compiled.active_layer,g,eps,0.):
        raise ValueError('the original bed is not genuinely already committed')
    cp=policy.gate()
    holders=ai._holders(compiled)
    hbytes,_=footprint(holders)
    budget,composition=ai.relaxation_host_budget_bytes(compiled)
    # Native copy census plus additional cold host outputs/small scalar receipts.
    policy.admit(3*hbytes+(32<<20),budget+hbytes+(32<<20),'one-time native GPU avalanche')
    source_digest=ai._digest(holders)
    d=to_device_tree(holders,cp)
    device_leaves(d,policy,what='initial avalanche holders')
    fraction=resolve_initial_available_fraction_array(compiled.sediment_availability_spec,g,
        [v.class_id for v in cfg.grain_classes.classes])
    dfraction=cp.asarray(fraction)
    before=to_host(d['voxel_column'].mass_kg.sum((0,1,2))+d['active_layer'].mass_kg.sum((0,1)))
    if any_true(d['water'].depth_m!=0.) or any_true(d['water'].mobile_mass_by_cell_class_kg!=0.):
        raise ValueError('initial water must be genuinely dry; water is never reset for wind')
    callback,box=make_availability_aware_avalanche_callback(spec,d['sediment_availability'],dfraction,
        fixed_base=d['fixed_base'],domain=d['domain'])
    result=force_commit_before_checkpoint(d['sediment_ledger'],d['committed_topography'],
        d['voxel_column'],d['active_layer'],g,eps,0.,avalanche_callback=callback,fixed_base=d['fixed_base'])
    # The actual native callback raises on stalled or iteration-limited solves.
    nv,na=result.new_voxel_column,result.new_active_layer
    committed,ledger,availability=result.new_committed_state,result.new_ledger,box.new_sediment_availability
    if availability is None or not is_already_committed(ledger,committed,nv,na,g,eps,0.):
        raise ValueError('native GPU commit did not publish the genuine committed holders')
    check_sediment_availability_state(availability,na,eps)
    check=avalanche_to_stability(nv,na,g,spec,eps,sediment_availability=availability,
        initial_available_fraction=dfraction,fixed_base=d['fixed_base'],domain=d['domain'])
    validate_avalanche_result(check,nv,na,g,eps)
    if not check.converged or check.stalled or check.iterations!=0 or check.new_voxel_column is not nv or check.new_active_layer is not na:
        raise ValueError('post-commit native GPU solve is not already stable')
    if committed.commit_count!=1 or committed.last_commit_time_s!=0.:
        raise ValueError('native preprocessing commit clock/counter changed unexpectedly')
    after=to_host(nv.mass_kg.sum((0,1,2))+na.mass_kg.sum((0,1)))
    net=to_host(result.avalanche_diagnostics['global_net_by_class_kg'])
    bound=float(summation_error_bound_kg(2*g.nx*g.ny*(nv.mass_kg.shape[2]+1),
        max(float(np.abs(before).sum()),float(np.abs(after).sum()))))
    if not np.isfinite(after).all() or not np.all(np.abs(after-before-net)<=bound):
        raise ValueError('native GPU whole-bed class budget does not close')
    published=dict(voxel_column=nv,active_layer=na,sediment_availability=availability,
        committed_topography=committed,sediment_ledger=ledger,water=d['water'],fixed_base=d['fixed_base'],domain=d['domain'])
    # Exactly one cold full-state download for the reusable initial landscape.
    host=to_host_tree(published)
    validate_domain_state(host['domain'],g.ny,g.nx,verify_content=True)
    validate_fixed_base_state(host['fixed_base'],g.ny,g.nx,verify_content=True)
    check_domain_inventory(host['domain'].valid_mask,context='one-time GPU avalanche',
        voxel=host['voxel_column'].mass_kg,active=host['active_layer'].mass_kg,
        available=host['sediment_availability'].available_mass_kg,bound=host['sediment_availability'].bound_mass_kg,
        committed_active=host['committed_topography'].committed_active_layer_mass_by_class_kg,
        committed_voxel=host['committed_topography'].committed_voxel_mass_by_class_kg)
    if ai._digest(holders)!=source_digest:
        raise ValueError('native GPU preprocessing changed the original host bed')
    # Read-only scalar projection of native diagnostic evidence; never a native capability.
    names=('converged','stalled','iterations','initial_max_slope_angle_deg','final_max_slope_angle_deg',
        'max_excess_angle_deg_before','max_excess_angle_deg_after','gross_moved_by_class_kg',
        'global_net_by_class_kg','numerical_residual_by_class_kg','numerical_residual_scalar_kg',
        'boundary_wrap_activity_kg','repose_angle_deg','convergence_angle_tolerance_deg','fixed_base_sha256',
        'base_governed_pair_count','base_governed_max_angle_deg','movable_max_unstable_angle_deg_after',
        'resolvable_supply_threshold_kg','retained_unresolvable_source_cell_count',
        'retained_unresolvable_supply_by_class_kg','retained_unresolvable_max_angle_deg')
    verification=ai._solver_scalars(SimpleNamespace(**to_host_tree({k:getattr(check,k) for k in names})))
    hcommitted=host['committed_topography']
    world=committed_elevation_m(hcommitted)
    record=dict(profile='masy.avalanche_initialization.native_cuda_genesis.v1',
        convergence=dict(converged=True,published_state_verification=verification,
            committed_solve_iterations=None,evidence='Native availability-aware callback returned; independently rechecked with native solver: stable in zero iterations'),
        native_semantics=dict(avalanching=dataclasses.asdict(spec),surface_edge_policy=g.surface_edge_policy,
            boundary_x=str(g.boundary_x.kind),boundary_y=str(g.boundary_y.kind),
            shape=list(nv.mass_kg.shape),fixed_base_sha256=host['fixed_base'].sha256,domain_sha256=host['domain'].sha256),
        commit=dict(commit_count_before=0,commit_count_after=1,inventory_before_hex=ai._hexes(before),
            inventory_after_hex=ai._hexes(after),inventory_bound_kg=bound,
            avalanche_global_net_hex=ai._hexes(net),stage_log=list(result.commit_stage_log),
            avalanche_applied=bool(result.avalanche_applied),
            committed_elevation_change_max_abs_m=float(cp.abs(result.committed_elevation_change_m).max())),
        holders=dict(source_digest_sha256=source_digest,source_unchanged=True,relaxed_digest_sha256=ai._digest(host)),
        memory=dict(host_initial_payload_bytes=hbytes,native_copy_budget_bytes=budget,composition=composition),
        preprocessing_backend='cupy',physical_uuid=policy.physical_uuid)
    return ai.RelaxedGenesis(source_case=compiled,**host,geometry=g,mass_resolution_kg=eps,time_s=0.,
        initial_available_fraction=fraction,world_elevation_m=world,active_mask=host['domain'].valid_mask,
        commit_result=None,record=record)
