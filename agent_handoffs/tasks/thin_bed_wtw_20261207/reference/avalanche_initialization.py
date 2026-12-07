"""One-time native MAPLE avalanche relaxation of a freshly compiled case.

Preprocessing only: a genuine host-NumPy ``CompiledCase`` is relaxed to repose ONCE,
at its unchanged compile clock, through MAPLE's own production commit transaction
(``force_commit_before_checkpoint``) carrying MAPLE's own availability-aware avalanche
callback (``make_availability_aware_avalanche_callback``, built with the case's own
fixed base and footprint domain). No wind, water, vegetation or moisture process
runs, no timestep elapses and no avalanche, slope, transfer, ledger or commit formula
lives here: only ordering, admission, native calls and audits.

Native semantics are taken verbatim from the compiled case: ``config.avalanching``
(repose angle, convergence tolerance, ``max_iterations``, mixture rule),
``config.geometry`` (including ``surface_edge_policy`` -- on a footprint the native
``build_domain_topology`` removes wrap/gap identifications under ``closed``), the
compiled ``FixedBaseState`` and the compiled ``DomainState``. Nothing is overridden.

The native callback raises ``AvalancheNonconvergenceError`` on an exhausted iteration
budget or a stall, and the commit transaction then publishes nothing and restores the
caller's buffers; this module turns that into ``AvalancheInitializationError`` and
never returns an unstable state. The original compiled holders are never mutated
(proved by a before/after content digest), and the relaxed state is returned as the
native holders the commit itself produced.

``export_relaxed_elevation_geotiff`` is a separate, optional, no-overwrite writer.

MAPLE source baseline this was written against (read-only, not verified at runtime):
79e22a80e0f8b77973fc8e1d7ab3ad7bee7c1806.
"""
from __future__ import annotations

import dataclasses
import hashlib
import os
from pathlib import Path

import numpy as np

HELPER = 'masy.avalanche_initialization.native_relaxed_genesis.v1'
MAPLE_SOURCE_BASELINE = '79e22a80e0f8b77973fc8e1d7ab3ad7bee7c1806'
FORCE_COMMIT_API = 'maple.surface.topographic_commit.commit.force_commit_before_checkpoint'
CALLBACK_API = 'maple.surface.avalanche.callback.make_availability_aware_avalanche_callback'
SOLVER_API = 'maple.surface.avalanche.solver.avalanche_to_stability'
SCOPE = ('one native forced commit at the unchanged compile clock with the native availability-aware avalanche '
         'callback; zero-wind preprocessing, not a wind/water/vegetation step; no physics implemented here')

# The exact stage sequence one native commit logs when ONLY the avalanche stage is real
# (commit.py: stage_log appends; the five later stages are the documented identity hooks).
EXPECTED_STAGE_LOG = (
    'validate_transaction', 'reconcile_pending_with_physical_state', 'avalanche_callback',
    'validate_avalanche_redistribution', 'record_avalanche_transfer',
    'water_callback(identity)', 'routing_callback(identity)', 'topographic_wind_callback(identity)',
    'vegetation_callback(identity)', 'stationary_solver_callback(identity)',
    'refresh_committed_elevation', 'publish_committed_state', 'clear_pending_ledger',
)

# Host budget multipliers (see ``relaxation_host_budget_bytes``).
VOLUME_COPY_MULTIPLIER = 10
LEDGER_COPY_MULTIPLIER = 3
CELL_CLASS_SCRATCH_ARRAYS = 32
CELL_SCRATCH_ARRAYS = 64

_HOLDER_NAMES = ('voxel_column', 'active_layer', 'sediment_availability', 'committed_topography',
                 'sediment_ledger', 'water', 'fixed_base', 'domain')


class AvalancheInitializationError(ValueError):
    """A refusal or failure of the relaxation; ``code`` names the boundary, ``diagnostics``
    carries whatever native evidence exists (e.g. the nonconverged solver's scalars)."""

    def __init__(self, code, detail, diagnostics=None):
        self.code = code
        self.diagnostics = diagnostics
        super().__init__(f'{HELPER} [{code}]: {detail}')


def _refuse(code, detail, diagnostics=None):
    return AvalancheInitializationError(code, detail, diagnostics)


@dataclasses.dataclass(frozen=True)
class RelaxedGenesis:
    """The relaxed initial state as NATIVE holders plus the untouched source case.

    ``voxel_column``, ``active_layer``, ``committed_topography`` and ``sediment_ledger``
    are the objects the native commit returned; ``sediment_availability`` is the native
    callback's result (an owned copy of the unchanged native state when the bed was
    already stable). ``water``, ``fixed_base`` and ``domain`` are the SAME immutable
    objects as ``source_case``'s. ``committed_topography.reference_elevation_m`` is, by
    the native commit's own design, the same array object as the source's reference.
    ``world_elevation_m`` is ``committed_elevation_m(committed_topography)`` (world datum
    when a fixed base is present, sediment datum otherwise; see ``record``).
    """

    source_case: object
    voxel_column: object
    active_layer: object
    sediment_availability: object
    committed_topography: object
    sediment_ledger: object
    water: object
    fixed_base: object
    domain: object
    geometry: object
    mass_resolution_kg: float
    time_s: float
    initial_available_fraction: np.ndarray
    world_elevation_m: np.ndarray
    active_mask: np.ndarray
    commit_result: object
    record: dict


# --------------------------------------------------------------------------------------
# Small host-only utilities (metadata, digests, packets). No physics.
# --------------------------------------------------------------------------------------
def _array_leaves(value, path, out=None):
    """(path, array) for every array reachable through dataclass fields / tuples / lists / dicts."""
    if out is None:
        out = []
    if value is None or isinstance(value, (str, bytes, bool, int, float, np.generic)):
        return out
    if hasattr(value, 'shape') and hasattr(value, 'dtype') and hasattr(value, 'nbytes'):
        out.append((path, value))
    elif dataclasses.is_dataclass(value) and not isinstance(value, type):
        for f in dataclasses.fields(value):
            _array_leaves(getattr(value, f.name), f'{path}.{f.name}', out)
    elif isinstance(value, (tuple, list)):
        for i, v in enumerate(value):
            _array_leaves(v, f'{path}[{i}]', out)
    elif isinstance(value, dict):
        for k in sorted(value, key=repr):
            _array_leaves(value[k], f'{path}[{k!r}]', out)
    return out


def _scalar_leaves(value, path, out=None):
    """(path, repr) for every plain scalar reachable through dataclass fields (clocks, counters, fingerprints)."""
    if out is None:
        out = []
    if value is None or isinstance(value, (str, bytes, bool, int, float, np.integer, np.floating)):
        out.append((path, repr(value)))
    elif dataclasses.is_dataclass(value) and not isinstance(value, type):
        for f in dataclasses.fields(value):
            _scalar_leaves(getattr(value, f.name), f'{path}.{f.name}', out)
    elif isinstance(value, (tuple, list)) and all(isinstance(v, (str, int, float, bool)) for v in value):
        out.append((path, repr(tuple(value))))
    return out


def _holders(compiled):
    return {name: getattr(compiled, name) for name in _HOLDER_NAMES}


def _digest(holders):
    """Content fingerprint of complete holders: every array's dtype, shape and bytes plus every scalar field.

    Read-only and copy-free for C-contiguous arrays; used only to PROVE the source case was not altered.
    """
    h = hashlib.sha256()
    for name in sorted(holders):
        for path, value in _scalar_leaves(holders[name], name):
            h.update(f'{path}={value};'.encode())
        for path, array in _array_leaves(holders[name], name):
            h.update(f'{path}|{array.dtype.str}|{tuple(array.shape)}|'.encode())
            h.update(np.ascontiguousarray(array).reshape(-1).view(np.uint8))
    return h.hexdigest()


def _hexes(vector):
    return [float(v).hex() for v in np.asarray(vector, dtype=np.float64).reshape(-1)]


def _class_inventory(voxel_column, active_layer):
    """Whole-bed per-class totals (the same two reductions the native avalanche validator reads)."""
    return voxel_column.mass_kg.sum(axis=(0, 1, 2)) + active_layer.mass_kg.sum(axis=(0, 1))


def _solver_scalars(result):
    """Host scalar/class packet of a native ``AvalancheResult`` (no landscape array)."""
    retained = result.retained_unresolvable_supply_by_class_kg
    return {
        'converged': bool(result.converged), 'stalled': bool(result.stalled), 'iterations': int(result.iterations),
        'initial_max_slope_angle_deg_hex': float(result.initial_max_slope_angle_deg).hex(),
        'final_max_slope_angle_deg_hex': float(result.final_max_slope_angle_deg).hex(),
        'max_excess_angle_deg_before_hex': float(result.max_excess_angle_deg_before).hex(),
        'max_excess_angle_deg_after_hex': float(result.max_excess_angle_deg_after).hex(),
        'gross_moved_by_class_kg_hex': _hexes(result.gross_moved_by_class_kg),
        'global_net_by_class_kg_hex': _hexes(result.global_net_by_class_kg),
        'numerical_residual_by_class_kg_hex': _hexes(result.numerical_residual_by_class_kg),
        'numerical_residual_scalar_kg_hex': float(result.numerical_residual_scalar_kg).hex(),
        'boundary_wrap_activity_kg_hex': float(result.boundary_wrap_activity_kg).hex(),
        'repose_angle_deg_hex': float(result.repose_angle_deg).hex(),
        'convergence_angle_tolerance_deg_hex': float(result.convergence_angle_tolerance_deg).hex(),
        'fixed_base_sha256': result.fixed_base_sha256,
        'base_governed_pair_count': int(result.base_governed_pair_count),
        'base_governed_max_angle_deg_hex': float(result.base_governed_max_angle_deg).hex(),
        'movable_max_unstable_angle_deg_after_hex': (
            None if result.movable_max_unstable_angle_deg_after is None
            else float(result.movable_max_unstable_angle_deg_after).hex()),
        'resolvable_supply_threshold_kg_hex': (
            None if result.resolvable_supply_threshold_kg is None
            else float(result.resolvable_supply_threshold_kg).hex()),
        'retained_unresolvable_source_cell_count': int(result.retained_unresolvable_source_cell_count),
        'retained_unresolvable_supply_by_class_kg_hex': None if retained is None else _hexes(retained),
        'retained_unresolvable_max_angle_deg_hex': float(result.retained_unresolvable_max_angle_deg).hex(),
    }


# --------------------------------------------------------------------------------------
# Host memory admission
# --------------------------------------------------------------------------------------
def relaxation_host_budget_bytes(compiled):
    """Conservative ADDITIONAL host bytes one relaxation may hold beyond the compiled case.

    Reads shapes/nbytes only. Returns ``(total_bytes, composition)``.

    ``commit_topography`` snapshots the voxel column and active layer (commit.py "Untrusted-
    callback window"), hands the avalanche callback isolated candidate copies, and copies the
    running state again for each of the five later lifecycle stages while the previous copy is
    still referenced. Inside the callback the native solver keeps the current state, one
    iteration's erosion and deposition results and the whole-column temporaries of its
    partition validation / surface diagnosis. Counted by name that is eight whole-volume
    copies at either peak (solve: snapshot + candidate + 3 states + 3 temporaries; lifecycle:
    snapshot + candidate + avalanche result + 2 stage copies + 3 temporaries);
    ``VOLUME_COPY_MULTIPLIER`` admits ten. The solver-temporary count is an ALLOWANCE, not a
    line-by-line census of the native exchange kernels. The ledger term covers the working
    copy that receives the avalanche transfer, the fresh zero ledger and one transient. The
    per-cell(-class) terms cover directed slopes, receipts, availability partitions, transfer
    accumulators and committed baselines; the footprint term is MAPLE's own
    ``avalanche_topology_workspace_bytes``.
    """
    from maple.core.parameters.geometry import surface_edge_closed
    from maple.surface.avalanche.transfer import avalanche_topology_workspace_bytes

    geometry = compiled.config.geometry
    voxel = int(compiled.voxel_column.mass_kg.nbytes)
    active = int(compiled.active_layer.mass_kg.nbytes)
    n_classes = int(compiled.active_layer.mass_kg.shape[-1])
    cells = int(geometry.ny) * int(geometry.nx)
    ledger = sum(int(a.nbytes) for _, a in _array_leaves(compiled.sediment_ledger, 'sediment_ledger'))
    composition = {
        'whole_volume_copies': VOLUME_COPY_MULTIPLIER * (voxel + active),
        'ledger_copies': LEDGER_COPY_MULTIPLIER * ledger,
        'cell_class_scratch': CELL_CLASS_SCRATCH_ARRAYS * 8 * cells * n_classes,
        'cell_scratch': CELL_SCRATCH_ARRAYS * 8 * cells,
        'footprint_topology': (0 if compiled.domain is None else int(avalanche_topology_workspace_bytes(
            cells, n_classes, availability=True, closed_edges=surface_edge_closed(geometry)))),
    }
    return sum(composition.values()), composition


def _admit_host(budget, max_host_bytes, host_reserve_bytes, available_bytes_fn):
    """Refuse before any native copy unless the declared budget fits BOTH the caller's cap and measured memory."""
    for name, value, minimum in (('max_host_bytes', max_host_bytes, 1), ('host_reserve_bytes', host_reserve_bytes, 0)):
        if type(value) is not int or value < minimum:
            raise _refuse('limits', f'{name} must be a plain integer >= {minimum}')
    if available_bytes_fn is None:
        from maple.aeolian.cohorts.capacity import default_available_memory_bytes as available_bytes_fn
    if not callable(available_bytes_fn):
        raise _refuse('limits', 'available_bytes_fn must be callable')
    need = budget + host_reserve_bytes
    if need > max_host_bytes:
        raise _refuse('limits', f'declared relaxation budget {budget} + reserve {host_reserve_bytes} bytes exceeds '
                                f'the caller cap max_host_bytes={max_host_bytes}; nothing was copied')
    available = available_bytes_fn()
    if isinstance(available, bool) or not isinstance(available, (int, np.integer)) or int(available) < 0:
        raise _refuse('limits', f'available host memory could not be measured (reader returned {available!r}); '
                                'fails closed, nothing was copied')
    if need > int(available):
        raise _refuse('limits', f'declared relaxation budget {budget} + reserve {host_reserve_bytes} bytes exceeds '
                                f'measured available host memory {int(available)}; nothing was copied')
    return int(available)


# --------------------------------------------------------------------------------------
# The relaxation
# --------------------------------------------------------------------------------------
def relax_compiled_case(compiled, *, max_host_bytes, available_bytes_fn=None, host_reserve_bytes=0,
                        initial_available_fraction=None, presolve_for_iteration_count=False):
    """Relax a freshly compiled host-NumPy ``CompiledCase`` to native repose and return ``RelaxedGenesis``.

    ``max_host_bytes`` (required): the caller's cap on ADDITIONAL host bytes; the declared
    budget (``relaxation_host_budget_bytes``) plus ``host_reserve_bytes`` must fit it and the
    measured available memory (``available_bytes_fn``; MAPLE's own
    ``default_available_memory_bytes`` when omitted, failing closed on an unmeasurable host)
    before any native copy or whole-volume validation is made.

    ``initial_available_fraction``: the resolved ``(ny, nx, n_classes)`` fallback fraction the
    native callback requires. Omitted, it is resolved from the compiled case's own
    ``sediment_availability_spec`` by MAPLE's resolver exactly as ``run_experiment`` does; a
    spec with declarative builders or programmatic maps is refused (that call would not
    reproduce the compiler's fractions) and must be passed explicitly.

    ``presolve_for_iteration_count``: the native callback discards the solver's
    ``AvalancheResult``, so the committed solve's iteration count is NOT observable. When
    True, the public ``avalanche_to_stability`` is first run on the same unmutated inputs with
    the same arguments solely to read its scalars (a second full solve; its state is dropped),
    and that twin is tied to the committed state bitwise through the maximum slope angle.

    Raises ``AvalancheInitializationError`` on any refusal, on native nonconvergence
    (``max_iterations`` exhausted or stalled) and on any failed post-commit audit. The source
    case is never modified.
    """
    from maple.case_tools.compilers.case_compiler import CompiledCase
    from maple.case_tools.validators.domain_footprint import check_domain_inventory
    from maple.core.backend import any_true, arrays_share_memory
    from maple.core.parameters.avalanching import AvalanchingSpec, validate_avalanching
    from maple.core.parameters.case_initialization import resolve_initial_available_fraction_array
    from maple.core.types.active_layer import ActiveLayerState
    from maple.core.types.domain import DomainState, validate_domain_state
    from maple.core.types.fixed_base import FixedBaseState, validate_fixed_base_state
    from maple.core.types.sediment_availability import SedimentAvailabilityState
    from maple.core.types.sediment_ledger import SedimentLedgerState, process_index
    from maple.core.types.topographic_commit import CommittedTopographyState, committed_elevation_m
    from maple.core.types.voxel import VoxelColumnState
    from maple.core.types.water import WaterState
    from maple.coupling.sediment_ledger.diagnostics import global_pending_mass_by_class_kg
    from maple.aeolian.cohorts.domain_routing import require_domain_matches_geometry
    from maple.surface.availability.validation import check_sediment_availability_state
    from maple.surface.avalanche.callback import (AvalancheNonconvergenceError,
                                                  make_availability_aware_avalanche_callback)
    from maple.surface.avalanche.solver import avalanche_to_stability
    from maple.surface.avalanche.validation import validate_avalanche_result
    from maple.surface.topographic_commit.commit import (CommitResult, force_commit_before_checkpoint,
                                                         identity_avalanche_callback, is_already_committed,
                                                         ledger_is_empty)
    from maple.surface.topographic_commit.height import check_committed_reference_consistent_with_fixed_base
    from maple.surface.voxels._numerics import summation_error_bound_kg

    # ---- 1. Cheap structural admission (types, residency, shapes, scalars; no whole-volume work) ----
    if type(compiled) is not CompiledCase:
        raise _refuse('case', f'a genuine maple CompiledCase is required, got {type(compiled).__name__}')
    if compiled.fixed_base_load_admission is not None or compiled.domain_load_admission is not None:
        raise _refuse('case', 'this CompiledCase carries a cold-load admission record: it was reconstructed by '
                              'load_compiled_case, not freshly compiled')
    voxel, active = compiled.voxel_column, compiled.active_layer
    availability, committed, ledger = compiled.sediment_availability, compiled.committed_topography, compiled.sediment_ledger
    water, fixed_base, domain = compiled.water, compiled.fixed_base, compiled.domain
    for name, value, kind in (
            ('voxel_column', voxel, VoxelColumnState), ('active_layer', active, ActiveLayerState),
            ('sediment_availability', availability, SedimentAvailabilityState),
            ('committed_topography', committed, CommittedTopographyState),
            ('sediment_ledger', ledger, SedimentLedgerState), ('water', water, WaterState)):
        if type(value) is not kind:
            raise _refuse('case', f'compiled.{name} must be exactly the native {kind.__name__}, '
                                  f'got {type(value).__name__}')
    if fixed_base is not None and type(fixed_base) is not FixedBaseState:
        raise _refuse('case', 'compiled.fixed_base is not a native FixedBaseState')
    if domain is not None and type(domain) is not DomainState:
        raise _refuse('case', 'compiled.domain is not a native DomainState')
    source_holders = _holders(compiled)
    for name, holder in source_holders.items():
        for path, array in _array_leaves(holder, name):
            if type(array) is not np.ndarray:
                raise _refuse('case', f'{path} is not a host NumPy array ({type(array).__name__}); the initial '
                                      'relaxation is a host-NumPy compile-stage operation')

    config = compiled.config
    geometry, spec = config.geometry, config.avalanching
    mass_resolution_kg = config.numerics.mass_resolution_kg
    n_classes = len(config.grain_classes.classes)
    ny, nx = int(geometry.ny), int(geometry.nx)
    if type(spec) is not AvalanchingSpec:
        raise _refuse('case', 'config.avalanching is not a native AvalanchingSpec')
    try:
        validate_avalanching(spec)
    except ValueError as exc:
        raise _refuse('case', f'config.avalanching fails its native validator: {exc}') from exc
    if spec.enabled is not True:
        raise _refuse('case', 'config.avalanching.enabled is False: the native callback would be the identity '
                              'no-op and nothing could be claimed relaxed')
    if voxel.mass_kg.ndim != 4 or active.mass_kg.shape != (ny, nx, n_classes) or (
            voxel.mass_kg.shape[0], voxel.mass_kg.shape[1], voxel.mass_kg.shape[3]) != (ny, nx, n_classes):
        raise _refuse('case', f'bed shapes {voxel.mass_kg.shape} / {active.mass_kg.shape} do not describe the '
                              f'compiled geometry ({ny}, {nx}) with {n_classes} class(es)')
    n_voxels = int(voxel.mass_kg.shape[2])
    time_s = committed.last_commit_time_s
    if (isinstance(committed.commit_count, bool) or not isinstance(committed.commit_count, (int, np.integer))
            or int(committed.commit_count) != 0 or float(time_s).hex() != (0.0).hex()):
        raise _refuse('case', f'a fresh compile is required (commit_count=0 at t=0.0), got commit_count='
                              f'{committed.commit_count!r}, last_commit_time_s={time_s!r}')
    try:
        if domain is not None:
            require_domain_matches_geometry(domain, geometry, caller=HELPER)
        if fixed_base is not None:
            validate_fixed_base_state(fixed_base, ny, nx)
    except ValueError as exc:
        raise _refuse('case', str(exc)) from exc

    # ---- 2. Host memory admission, before any native copy or whole-volume validation ----
    budget, composition = relaxation_host_budget_bytes(compiled)
    available = _admit_host(budget, max_host_bytes, host_reserve_bytes, available_bytes_fn)

    # ---- 3. Native validation of the complete fresh state ----
    try:
        if domain is not None:
            validate_domain_state(domain, ny, nx, verify_content=True)
        if fixed_base is not None:
            validate_fixed_base_state(fixed_base, ny, nx, verify_content=True)
        check_sediment_availability_state(availability, active, mass_resolution_kg)
        fresh = is_already_committed(ledger, committed, voxel, active, geometry, mass_resolution_kg, time_s)
    except (ValueError, TypeError) as exc:
        raise _refuse('case', f'native validation of the compiled state failed: {exc}') from exc
    if not fresh:
        raise _refuse('case', 'the native already-committed predicate refuses the compiled state (pending ledger '
                              'content, or a bed that is not bitwise its committed inventories): not a fresh compile')
    if any_true(water.depth_m != 0.0) or any_true(water.mobile_mass_by_cell_class_kg != 0.0):
        raise _refuse('case', 'the compiled water state is not exactly dry; the relaxation runs no water stage and '
                              'refuses to skip one for carried water')

    if initial_available_fraction is None:
        availability_spec = compiled.sediment_availability_spec
        if (availability_spec.builder is not None or availability_spec.builder_by_class
                or availability_spec.available_fraction_map_by_class):
            raise _refuse('case', 'sediment_availability authors builders/maps; pass the resolved '
                                  'initial_available_fraction explicitly (the builder-free resolver call would '
                                  'not reproduce the compiled fractions)')
        initial_available_fraction = resolve_initial_available_fraction_array(
            availability_spec, geometry, [gc.class_id for gc in config.grain_classes.classes])
    if type(initial_available_fraction) is not np.ndarray:
        raise _refuse('case', 'initial_available_fraction must be a host NumPy array')

    base_kw = {} if fixed_base is None else {'fixed_base': fixed_base}
    domain_kw = {} if domain is None else {'domain': domain}
    source_digest = _digest(source_holders)
    source_writeable = (bool(voxel.mass_kg.flags.writeable), bool(active.mass_kg.flags.writeable))
    inventory_before = np.asarray(_class_inventory(voxel, active), dtype=np.float64)

    def _require_source_preserved(when):
        if _digest(source_holders) != source_digest or source_writeable != (
                bool(voxel.mass_kg.flags.writeable), bool(active.mass_kg.flags.writeable)):
            raise _refuse('source_mutated', f'the source CompiledCase holders changed {when}; the relaxation is void')

    def _nonconverged(exc, where):
        scalars = _solver_scalars(exc.result)
        _require_source_preserved(f'during a nonconverged {where}')
        return _refuse('nonconvergence',
                       f'native avalanche did not converge in the {where} (iterations={scalars["iterations"]}, '
                       f'stalled={scalars["stalled"]}, max_iterations={int(spec.max_iterations)}); nothing was '
                       f'published and the source case is unchanged: {exc}', scalars)

    # ---- 4. Optional diagnostic twin solve (scalars only; state dropped before the commit) ----
    twin = None
    if presolve_for_iteration_count is not False:
        if presolve_for_iteration_count is not True:
            raise _refuse('limits', 'presolve_for_iteration_count must be a plain bool')
        try:
            twin_result = avalanche_to_stability(
                voxel, active, geometry, spec, mass_resolution_kg, sediment_availability=availability,
                initial_available_fraction=initial_available_fraction, **base_kw, **domain_kw)
        except (ValueError, TypeError, FloatingPointError) as exc:
            _require_source_preserved('during a failed diagnostic solve')
            raise _refuse('native_solver', f'the diagnostic native solve raised: {exc}') from exc
        twin = _solver_scalars(twin_result)
        if not twin_result.converged:
            del twin_result
            _require_source_preserved('during a nonconverged diagnostic solve')
            raise _refuse('nonconvergence',
                          f'native avalanche_to_stability did not converge (iterations={twin["iterations"]}, '
                          f'stalled={twin["stalled"]}, max_iterations={int(spec.max_iterations)}); nothing was '
                          'committed', twin)
        del twin_result

    # ---- 5. The native production commit with the native availability-aware avalanche callback ----
    try:
        callback, box = make_availability_aware_avalanche_callback(
            spec, availability, initial_available_fraction, **base_kw, **domain_kw)
    except (ValueError, TypeError) as exc:
        raise _refuse('native_commit', f'the native avalanche callback factory raised: {exc}') from exc
    if callback is identity_avalanche_callback or getattr(callback, 'avalanche_spec', None) is not spec or (
            getattr(callback, 'fixed_base', None) is not fixed_base or getattr(callback, 'domain', None) is not domain):
        raise _refuse('native_commit', 'the native factory did not return the canonical solver-backed callback '
                                       'for this exact spec/base/domain')
    try:
        result = force_commit_before_checkpoint(
            ledger, committed, voxel, active, geometry, mass_resolution_kg, time_s,
            avalanche_callback=callback, **base_kw)
    except AvalancheNonconvergenceError as exc:
        raise _nonconverged(exc, 'forced commit') from exc
    except (ValueError, TypeError, FloatingPointError) as exc:
        _require_source_preserved('during a failed native commit')
        raise _refuse('native_commit', f'the native forced commit raised; nothing was published: {exc}') from exc
    if type(result) is not CommitResult:
        raise _refuse('native_commit', 'the public force commit returned a foreign result type')

    # ---- 6. Audits (native validators and exact relations only); nothing is returned before all pass ----
    new_voxel, new_active = result.new_voxel_column, result.new_active_layer
    new_committed, new_ledger = result.new_committed_state, result.new_ledger
    new_availability = box.new_sediment_availability
    _require_source_preserved('across the native commit')
    try:
        if tuple(result.commit_stage_log) != EXPECTED_STAGE_LOG:
            raise ValueError(f'unexpected native commit stage log {tuple(result.commit_stage_log)!r}')
        if result.new_reconciliation_baseline is not None:
            raise ValueError('the legacy (implicit committed baseline) commit returned a reconciliation baseline')
        if type(new_voxel) is not VoxelColumnState or type(new_active) is not ActiveLayerState or (
                type(new_committed) is not CommittedTopographyState or type(new_ledger) is not type(ledger)
                or type(new_availability) is not SedimentAvailabilityState):
            raise ValueError('the native commit/callback returned a foreign holder type')
        if new_voxel.mass_kg.shape != voxel.mass_kg.shape or new_active.mass_kg.shape != active.mass_kg.shape:
            raise ValueError('the native commit changed a bed shape')
        availability_ownership = 'native_callback_result'
        if new_availability is availability:
            # Zero avalanche iterations: the native box still holds the caller's own object.
            # Give the returned state its own storage (a byte copy of the unchanged native state).
            new_availability = dataclasses.replace(availability, **{
                f.name: getattr(availability, f.name).copy() for f in dataclasses.fields(availability)
                if type(getattr(availability, f.name)) is np.ndarray})
            availability_ownership = 'owned_copy_of_unchanged_native_state'
        for name, new_array, old_array in (
                ('voxel_column.mass_kg', new_voxel.mass_kg, voxel.mass_kg),
                ('active_layer.mass_kg', new_active.mass_kg, active.mass_kg),
                ('sediment_availability.available_mass_kg', new_availability.available_mass_kg, availability.available_mass_kg),
                ('sediment_availability.bound_mass_kg', new_availability.bound_mass_kg, availability.bound_mass_kg),
                ('committed inventory (active)', new_committed.committed_active_layer_mass_by_class_kg,
                 committed.committed_active_layer_mass_by_class_kg),
                ('committed inventory (voxel)', new_committed.committed_voxel_mass_by_class_kg,
                 committed.committed_voxel_mass_by_class_kg),
                ('ledger pending', new_ledger.pending_bed_mass_change_kg, ledger.pending_bed_mass_change_kg)):
            if type(new_array) is not np.ndarray or arrays_share_memory(new_array, old_array):
                raise ValueError(f'relaxed {name} is not an independently owned host array')
        if new_committed.reference_elevation_m is not committed.reference_elevation_m:
            raise ValueError('the committed reference elevation object was replaced')
        if (int(new_committed.commit_count) != int(committed.commit_count) + 1
                or float(new_committed.last_commit_time_s).hex() != float(time_s).hex()):
            raise ValueError('committed clock/counter are not the native post-commit values at the unchanged clock')
        if tuple(new_ledger.present_processes) != tuple(ledger.present_processes):
            raise ValueError('the cleared ledger changed its process mapping')
        if not ledger_is_empty(new_ledger) or np.any(np.asarray(global_pending_mass_by_class_kg(new_ledger)) != 0.0):
            raise ValueError('the native ledger is not completely empty after the forced commit')
        if not is_already_committed(new_ledger, new_committed, new_voxel, new_active, geometry,
                                    mass_resolution_kg, time_s):
            raise ValueError('the native already-committed predicate refuses the relaxed state')
        world_discrepancy_m = check_committed_reference_consistent_with_fixed_base(
            new_committed, geometry, fixed_base, n_voxels=n_voxels, operation=HELPER)
        check_sediment_availability_state(new_availability, new_active, mass_resolution_kg)
        if domain is not None:
            check_domain_inventory(
                domain.valid_mask, context=HELPER, voxel_mass_kg=new_voxel.mass_kg,
                active_layer_mass_kg=new_active.mass_kg, available_mass_kg=new_availability.available_mass_kg,
                bound_mass_kg=new_availability.bound_mass_kg,
                committed_active_layer_mass_kg=new_committed.committed_active_layer_mass_by_class_kg,
                committed_voxel_mass_kg=new_committed.committed_voxel_mass_by_class_kg)

        # Whole-bed class inventories: changed only by the native avalanche net, within the native bound.
        diagnostics = result.avalanche_diagnostics
        inventory_after = np.asarray(_class_inventory(new_voxel, new_active), dtype=np.float64)
        net = np.asarray(diagnostics['global_net_by_class_kg'], dtype=np.float64).reshape(-1)
        scale = max(float(np.abs(inventory_before).sum()), float(np.abs(inventory_after).sum()))
        inventory_bound_kg = float(summation_error_bound_kg(2 * ny * nx * (n_voxels + 1), scale))
        if (inventory_after.shape != (n_classes,) or net.shape != (n_classes,) or not np.isfinite(inventory_after).all()
                or not np.isfinite(net).all()
                or not np.all(np.abs(inventory_after - inventory_before - net) <= inventory_bound_kg)):
            raise ValueError('the native commit changed whole-bed class inventories beyond its native bound')

        # Independent native re-diagnosis of the PUBLISHED state: the solver's own stop rule,
        # with the same spec/base/footprint, must find it stable without moving anything.
        check = avalanche_to_stability(
            new_voxel, new_active, geometry, spec, mass_resolution_kg, sediment_availability=new_availability,
            initial_available_fraction=initial_available_fraction, **base_kw, **domain_kw)
        validate_avalanche_result(check, new_voxel, new_active, geometry, mass_resolution_kg)
        verification = _solver_scalars(check)
        if (check.converged is not True or check.stalled is not False or check.iterations != 0
                or check.new_voxel_column is not new_voxel or check.new_active_layer is not new_active):
            raise ValueError(f'native re-diagnosis of the relaxed state is not a zero-iteration converged solve: '
                             f'{verification!r}')
        if float(check.repose_angle_deg).hex() != float(spec.repose_angle_deg).hex() or (
                float(check.convergence_angle_tolerance_deg).hex() != float(spec.convergence_angle_tolerance_deg).hex()):
            raise ValueError('the native solver echoed another repose angle or convergence tolerance')
        if twin is not None and twin['final_max_slope_angle_deg_hex'] != verification['initial_max_slope_angle_deg_hex']:
            raise ValueError('the diagnostic twin solve and the committed state disagree bitwise on the maximum '
                             'slope angle; the twin iteration count does not describe the committed solve')
        del check
        if fixed_base is not None:
            validate_fixed_base_state(fixed_base, ny, nx, verify_content=True)
        if domain is not None:
            validate_domain_state(domain, ny, nx, verify_content=True)
        world_elevation_m = committed_elevation_m(new_committed)
    except (ValueError, TypeError, FloatingPointError) as exc:
        if isinstance(exc, AvalancheInitializationError):
            raise
        raise _refuse('audit', f'post-commit audit failed; no relaxed state is returned: {exc}') from exc
    _require_source_preserved('during the post-commit audits')

    avalanching = process_index('avalanching')
    active_mask = np.ones((ny, nx), dtype=bool) if domain is None else domain.valid_mask
    record = {
        'profile': HELPER, 'status': 'native_relaxed', 'scope': SCOPE, 'maple_source_baseline': MAPLE_SOURCE_BASELINE,
        'compiled_code_version': compiled.code_version, 'case_name': compiled.case_name,
        'apis': {'commit': FORCE_COMMIT_API, 'callback': CALLBACK_API, 'verification': SOLVER_API},
        'clock_s_hex': float(time_s).hex(),
        'native_semantics': {
            'avalanching': dataclasses.asdict(spec),
            'surface_edge_policy': geometry.surface_edge_policy,
            'boundary_x': str(geometry.boundary_x.kind), 'boundary_y': str(geometry.boundary_y.kind),
            'mass_resolution_kg_hex': float(mass_resolution_kg).hex(),
            'fixed_base_sha256': None if fixed_base is None else fixed_base.sha256,
            'domain_sha256': None if domain is None else domain.sha256,
            'domain_n_valid': None if domain is None else int(domain.n_valid),
            'shape': [ny, nx, n_voxels, n_classes],
        },
        'convergence': {
            'converged': True,
            'evidence': [
                'the native callback raises AvalancheNonconvergenceError unless AvalancheResult.converged is True '
                '(callback.py _finish_native_avalanche_callback_result); the commit returned',
                'the native callback ran validate_avalanche_result and the exact-zero-outside-footprint proof on '
                'its result before returning it',
                'commit_stage_log is exactly EXPECTED_STAGE_LOG (the avalanche stage ran; every later stage identity)',
                'avalanche_to_stability re-run on the published holders with the same spec/base/domain returned '
                'converged=True, stalled=False, iterations=0 and passed validate_avalanche_result',
            ],
            'committed_solve_iterations': None,
            'committed_solve_iterations_note': (
                'not observable: the native AvalancheCallback returns only (voxel_column, active_layer) and '
                'discards its AvalancheResult'),
            'twin_presolve': twin,
            'twin_presolve_note': (
                None if twin is None else
                'a separate avalanche_to_stability call on the same unmutated inputs and arguments; tied to the '
                'committed state by a bitwise-equal maximum slope angle, not read from the committed solve itself'),
            'published_state_verification': verification,
        },
        'commit': {
            'stage_log': list(result.commit_stage_log), 'avalanche_applied': bool(result.avalanche_applied),
            'commit_count_before': int(committed.commit_count), 'commit_count_after': int(new_committed.commit_count),
            'avalanche_net_source_removed_hex': _hexes(diagnostics['source_removed_by_class_kg']),
            'avalanche_net_destination_added_hex': _hexes(diagnostics['destination_added_by_class_kg']),
            'avalanche_net_gross_moved_hex': _hexes(diagnostics['gross_moved_by_class_kg']),
            'avalanche_global_net_hex': _hexes(net),
            'ledger_avalanching_process_total_hex': _hexes(result.pre_commit_process_totals_kg[avalanching]),
            'ledger_avalanching_gross_activity_hex': _hexes(diagnostics['gross_physical_activity_by_class_kg']),
            'pre_commit_pending_mass_hex': _hexes(result.pre_commit_pending_mass_by_class_kg),
            'pre_commit_residual_report': result.pre_commit_residual_report,
            'committed_elevation_change_max_abs_m': float(np.abs(result.committed_elevation_change_m).max()),
            'inventory_before_hex': _hexes(inventory_before), 'inventory_after_hex': _hexes(inventory_after),
            'inventory_bound_kg': inventory_bound_kg,
            'ledger_empty_after': True, 'already_committed_predicate': True,
            'fixed_base_world_reference_max_discrepancy_m': float(world_discrepancy_m),
        },
        'holders': {
            'source_digest_sha256': source_digest, 'source_unchanged': True,
            'relaxed_digest_sha256': _digest({
                'voxel_column': new_voxel, 'active_layer': new_active, 'sediment_availability': new_availability,
                'committed_topography': new_committed, 'sediment_ledger': new_ledger, 'water': water,
                'fixed_base': fixed_base, 'domain': domain}),
            'sediment_availability_ownership': availability_ownership,
            'shared_by_identity_with_source': ['water', 'fixed_base', 'domain',
                                               'committed_topography.reference_elevation_m'],
            'elevation_datum': 'world (sediment height + fixed base)' if fixed_base is not None else 'sediment datum (no fixed base)',
        },
        'memory': {'declared_budget_bytes': budget, 'composition': composition, 'max_host_bytes': max_host_bytes,
                   'host_reserve_bytes': host_reserve_bytes, 'available_host_bytes_at_admission': available},
    }
    return RelaxedGenesis(
        source_case=compiled, voxel_column=new_voxel, active_layer=new_active,
        sediment_availability=new_availability, committed_topography=new_committed, sediment_ledger=new_ledger,
        water=water, fixed_base=fixed_base, domain=domain, geometry=geometry,
        mass_resolution_kg=mass_resolution_kg, time_s=time_s,
        initial_available_fraction=initial_available_fraction, world_elevation_m=world_elevation_m,
        active_mask=active_mask, commit_result=result, record=record)


# --------------------------------------------------------------------------------------
# Optional, separate GeoTIFF export (no MAPLE state is touched)
# --------------------------------------------------------------------------------------
# (code, name, extratag item type, required)
_GEOTIFF_TAGS = (
    (33550, 'ModelPixelScaleTag', 'd'), (33922, 'ModelTiepointTag', 'd'), (34264, 'ModelTransformationTag', 'd'),
    (34735, 'GeoKeyDirectoryTag', 'H'), (34736, 'GeoDoubleParamsTag', 'd'), (34737, 'GeoAsciiParamsTag', 's'),
    (42113, 'GDAL_NODATA', 's'),
)
_ROW_ORDERS = ('north_to_south', 'south_to_north')


def _geotiff_contract(path):
    """``(shape, {code: canonical value})`` of a single-page 2-D GeoTIFF's directory. No pixel is decoded."""
    import tifffile

    kinds = {code: kind for code, _name, kind in _GEOTIFF_TAGS}
    with tifffile.TiffFile(path) as handle:
        if len(handle.pages) != 1:
            raise _refuse('geotiff', f'{path}: exactly one page is supported, found {len(handle.pages)}')
        page = handle.pages[0]
        shape = tuple(int(n) for n in page.shape)
        if len(shape) != 2:
            raise _refuse('geotiff', f'{path}: a single-band 2-D raster is required, got shape {shape}')
        tags = {}
        for tag in page.tags:
            kind = kinds.get(int(tag.code))
            if kind is None:
                continue
            value = tag.value
            if kind == 's':
                text = value.decode('ascii') if isinstance(value, bytes) else value
                if not isinstance(text, str):
                    raise _refuse('geotiff', f'{path}: tag {tag.code} is not ASCII text')
                tags[int(tag.code)] = text.rstrip('\x00')
            elif kind == 'H':
                tags[int(tag.code)] = tuple(int(v) for v in np.atleast_1d(np.asarray(value)).reshape(-1))
            else:
                tags[int(tag.code)] = tuple(float(v) for v in np.atleast_1d(np.asarray(value)).reshape(-1))
    return shape, tags


def _tags_identical(a, b):
    def key(tags):
        return {code: (value if isinstance(value, str) else tuple(
            v if isinstance(v, int) else float(v).hex() for v in value)) for code, value in tags.items()}
    return key(a) == key(b)


def export_relaxed_elevation_geotiff(original_geotiff_path, output_path, world_elevation_m, active_mask, *, row_order):
    """Write a NEW single-band float64 GeoTIFF of ``world_elevation_m`` carrying the original's georeferencing.

    ``world_elevation_m`` / ``active_mask`` are in MAPLE's row 0 = south model orientation (e.g.
    ``RelaxedGenesis.world_elevation_m`` / ``.active_mask``); ``row_order`` is the ORIGINAL
    file's declared row order (the case's own ``import`` ``row_order``) and is inverted with
    MAPLE's own ``orient_rows_to_south_first`` (a pure row flip, its own inverse). Cells outside
    ``active_mask`` receive the original ``GDAL_NODATA`` value.

    Preserved verbatim from the original directory: ModelPixelScaleTag, ModelTiepointTag,
    ModelTransformationTag (if present), GeoKeyDirectoryTag, GeoDoubleParamsTag,
    GeoAsciiParamsTag and GDAL_NODATA. Only the original's directory is read, never its pixels.

    Never overwrites: ``output_path`` is created exclusively and must differ from the original.
    After writing, the file is re-read and its georeferencing tags, nodata mask and every pixel
    (hence every valid elevation) are compared bitwise with what was requested; on any failure
    the file THIS call created is removed and ``AvalancheInitializationError`` is raised.

    This function does not know which grid or vertical datum the model ran on: the raster
    shape must equal the original's, and the caller is responsible for the case having
    imported the original without resampling, cropping or a vertical transform.
    """
    import tifffile
    from maple.case_tools.importers.readers import orient_rows_to_south_first

    if row_order not in _ROW_ORDERS:
        raise _refuse('geotiff', f'row_order must be one of {_ROW_ORDERS}, got {row_order!r}')
    original, target = Path(original_geotiff_path), Path(output_path)
    if not original.is_file():
        raise _refuse('geotiff', f'original GeoTIFF {original} does not exist')
    if target.exists() or target.resolve() == original.resolve():
        raise _refuse('geotiff', f'{target} already exists (or is the original); refusing to overwrite')
    if type(world_elevation_m) is not np.ndarray or world_elevation_m.dtype != np.float64 or world_elevation_m.ndim != 2:
        raise _refuse('geotiff', 'world_elevation_m must be a 2-D float64 host array')
    if type(active_mask) is not np.ndarray or active_mask.dtype != np.bool_ or active_mask.shape != world_elevation_m.shape:
        raise _refuse('geotiff', 'active_mask must be a bool host array of the elevation shape')

    shape, tags = _geotiff_contract(original)
    if shape != tuple(world_elevation_m.shape):
        raise _refuse('geotiff', f'model raster shape {tuple(world_elevation_m.shape)} differs from the original '
                                 f'GeoTIFF shape {shape}; no resampling or cropping is performed')
    if 34735 not in tags or not ((33550 in tags and 33922 in tags) or 34264 in tags):
        raise _refuse('geotiff', 'the original carries no GeoKeyDirectoryTag with a pixel-scale/tiepoint pair or '
                                 'a model transformation; nothing to georeference the export with')
    if not np.isfinite(world_elevation_m[active_mask]).all():
        raise _refuse('geotiff', 'world_elevation_m is not finite on every active cell')
    nodata = None
    if 42113 in tags:
        try:
            nodata = float(tags[42113].strip())
        except ValueError:
            raise _refuse('geotiff', f'the original GDAL_NODATA {tags[42113]!r} is not a number') from None
    if not active_mask.all():
        if nodata is None:
            raise _refuse('geotiff', 'inactive cells exist but the original declares no GDAL_NODATA to mark them')
        if not np.isnan(nodata) and bool((world_elevation_m[active_mask] == nodata).any()):
            raise _refuse('geotiff', 'an active elevation equals the GDAL_NODATA value; the mask would be ambiguous')

    fill = np.float64(0.0 if nodata is None else nodata)
    raster, _ = orient_rows_to_south_first(np.where(active_mask, world_elevation_m, fill), row_order)
    mask, _ = orient_rows_to_south_first(active_mask, row_order)
    raster = np.ascontiguousarray(raster, dtype=np.float64)
    mask = np.ascontiguousarray(mask, dtype=np.bool_)
    extratags = [(code, kind, 0 if kind == 's' else len(tags[code]), tags[code], True)
                 for code, _name, kind in _GEOTIFF_TAGS if code in tags]

    descriptor = os.open(target, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)  # exclusive: never an overwrite
    os.close(descriptor)
    try:
        tifffile.imwrite(target, raster, photometric='minisblack', metadata=None, extratags=extratags)
        written_shape, written_tags = _geotiff_contract(target)
        if written_shape != shape or not _tags_identical(written_tags, tags):
            raise _refuse('geotiff', 'the written georeferencing tags are not identical to the original')
        written = np.asarray(tifffile.imread(target))
        if written.dtype != np.float64 or written.shape != raster.shape:
            raise _refuse('geotiff', f'the written raster is {written.dtype} {written.shape}, not float64 {raster.shape}')
        written = np.ascontiguousarray(written)
        if not np.array_equal(written.view(np.uint64), raster.view(np.uint64)):
            raise _refuse('geotiff', 'the written pixels are not bitwise the requested raster')
        if nodata is not None:
            written_mask = ~np.isnan(written) if np.isnan(nodata) else written != nodata
            if not np.array_equal(written_mask, mask):
                raise _refuse('geotiff', 'the nodata mask read back from the export is not the active mask')
        if not np.array_equal(written[mask].view(np.uint64), raster[mask].view(np.uint64)):
            raise _refuse('geotiff', 'valid elevations read back from the export are not bitwise the input')
        digest = hashlib.sha256()
        with open(target, 'rb') as handle:
            for block in iter(lambda: handle.read(1 << 20), b''):
                digest.update(block)
    except BaseException:
        try:
            os.unlink(target)  # only the file this call created exclusively
        except OSError:
            pass
        raise
    names = {code: name for code, name, _kind in _GEOTIFF_TAGS}
    return {
        'path': str(target), 'sha256': digest.hexdigest(), 'shape': list(shape), 'dtype': 'float64',
        'row_order': row_order, 'gdal_nodata': None if nodata is None else tags[42113],
        'n_active': int(mask.sum()), 'preserved_tags': [names[code] for code in sorted(tags)],
        'verified': ['georeferencing tags identical to the original', 'nodata mask equals the active mask',
                     'all pixels (valid elevations included) bitwise equal to the request'],
        'original': str(original),
    }
