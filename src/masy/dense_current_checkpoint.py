"""Opt-in CURRENT CPU codec scope for fresh bare aerodynamic Dense NumPy checkpoints.

Separately named from the historical passive codec. Nothing here edits, rebinds or
monkeypatches `dense_original_inputs._TYPES`, its defaults, schema/profile markers or
any source identifier. Outside an entered scope the historical API is unchanged
(`dense_original_inputs._registry` consults this module only when it is already
imported AND a scope is live in the calling context; otherwise it returns None).

Authority:
  * A genuine sealed `maple_syrup.native_case_profile.NativeSourceProfile` for
    `native_maple_terrain_20261222_case_latitude_cpu_v1` (CPU, no device capability)
    is required, cold-rechecked at scope entry and BEFORE and AFTER every operation,
    and must carry exactly MAPLE commit 4b90cba..., MAPLE package 273e62b5... and
    SYRUP package 7c3a2d6c.... The separately named reconciled factory admits
    exactly the reviewed c3dd07dd package through its own closed contract.
    The grid factory separately admits MAPLE47c1/a2ff9e0f with SYRUP9b320f5b.
    No duck typing or caller-selected source table.
  * The current registry rows are code-owned literals below: the historical rows,
    with exactly three classes replaced by their reviewed current field tuples
    (historical tuple + appended fields only). Every class is resolved from a
    code-owned module constant, must live under the authenticated MAPLE bundle /
    SYRUP package root, and must match its literal fields exactly. No class name or
    module is ever read from a checkpoint; no eval/pickle/dynamic import.
  * Every record's source identity must name the authenticated MAPLE/SYRUP package
    digests and this exact MASY package's content digest. Old records / old expected
    identities refuse; nothing is converted.
  * Declared route only: bare aerodynamic detachment_transport_deposition, no
    COMSALT, no regional slope, no fixed base, no irregular domain, no external
    water carry, legacy surface edge policy. Every native validator still runs.

Scope rules: one ContextVar, bound to the entering thread; non-nested; single-use;
restored on exceptions; a copied context that outlives it fails closed with
scope_invalid instead of adopting historical behaviour. Registry use is admitted only inside one of this scope's own
operations (a raw `dense_original_inputs`/passive call inside the `with` refuses).

The wire schema/profile markers of the wrapped formats are NOT changed (the existing
passive wrapper hard-checks them in a file outside this change). Records are instead
discriminated by their sealed source identity and by exact native field rows, which
the historical registry refuses. The physical bridge consults the same explicit
scope for the current BedContext fields. No GPU/windowed/growing/active/full-run
readiness is implied.
"""

from __future__ import annotations

import contextvars
import dataclasses
import importlib
import sys
import threading
import types
from pathlib import Path

from masy import dense_original_inputs as oi

CODEC_PROFILE = "masy.dense_current_cpu_codec.maple4b90_syrup7c3a.v1"
SOURCE_PROFILE_NAME = "native_maple_terrain_20261222_case_latitude_cpu_v1"
MAPLE_COMMIT = "4b90cbaf31bf611e318fa2995bd161a97e92b6ca"
MAPLE_PACKAGE_DIGEST = "273e62b5b8e84d2df158d4ca42bc12e7841d739a56865894b86d5cc447ce21cf"
SYRUP_PACKAGE_DIGEST = "7c3a2d6c7e6d7968a1fa3f0a9342219b6441df2e234ca4c61b6c899898dd212f"

# Closed source contracts. The original public factory retains its exact pair;
# the reconciled factory selects its own literal contract, never a caller hash.
RECONCILED_CODEC_PROFILE = "masy.dense_reconciled_cpu_codec.maple4b90_syrupc3dd.v1"
RECONCILED_SYRUP_PACKAGE_DIGEST = "c3dd07ddc8849f8781500964995233bc2daf61a5262868da5ae64bf119a63581"
GRID_CODEC_PROFILE = "masy.dense_grid_cpu_codec.maple47c1_syrup9b32.v1"
GRID_SYRUP_PACKAGE_DIGEST = "9b320f5b467acc59389a408400e9fd9e08f1ac38ae05a44cfef1c94ce5976b6f"
GRID_MAPLE_COMMIT = "47c1c5029baf4cf991388edc1e770a6e9d7dfbfb"
GRID_MAPLE_PACKAGE_DIGEST = "a2ff9e0fa4a9ed417b36c0ccaa41af8f067e6898ed79ab3f89cb20e536ef95cf"
_SOURCE_CONTRACTS = types.MappingProxyType({
    CODEC_PROFILE: (SYRUP_PACKAGE_DIGEST, "PLANAR_TERRAIN_PROFILE_NAME",
                    SOURCE_PROFILE_NAME, MAPLE_COMMIT, MAPLE_PACKAGE_DIGEST),
    RECONCILED_CODEC_PROFILE: (RECONCILED_SYRUP_PACKAGE_DIGEST, "CURRENT_TERRAIN_PROFILE_NAME",
                              SOURCE_PROFILE_NAME, MAPLE_COMMIT, MAPLE_PACKAGE_DIGEST),
    GRID_CODEC_PROFILE: (GRID_SYRUP_PACKAGE_DIGEST, "GRID_TERRAIN_PROFILE_NAME",
                         "native_maple_terrain_20261227_case_latitude_cpu_v1",
                         GRID_MAPLE_COMMIT, GRID_MAPLE_PACKAGE_DIGEST),
})

_GEOMETRY = ("maple.core.parameters.geometry", "GeometrySpec")
_SCHEDULER = ("maple.aeolian.scheduler.state", "SchedulerPhysicsConfig")
_CONTEXT = ("maple_syrup.sediment_bed", "BedContext")

# Reviewed native rows from MAPLE4b90 / SYRUP7c3a. The reconciled c3dd contract
# and grid-current contracts have the same complete field census; exact runtime
# equality remains mandatory for each independently pinned source pair.
_CURRENT_FIELDS = types.MappingProxyType({
    _GEOMETRY: (
        "nx", "ny", "dx_m", "dy_m", "boundary_x", "boundary_y", "voxel_dz_m",
        "bulk_density_kg_m3", "active_layer_thickness_m", "voxel_growth",
        "surface_edge_policy",
    ),
    _SCHEDULER: (
        "geometry", "grain_classes", "fluid_threshold_spec", "aerodynamic_detachment_spec",
        "particle_transport", "hop_bins", "aeolian_process_mode", "impact_rebound_splash_spec",
        "feedback_spec", "avalanching_spec", "process_scheduler_spec", "topographic_commit_spec",
        "mass_resolution_kg", "outer_timestep_s", "detachment_source", "prescribed_detachment",
        "reduced_detachment", "stationary_continuation_spec", "dormancy_spec",
        "water_coupling_spec", "topographic_wind_spec", "flow_separation_spec",
        "vegetation_wake_spec", "spatial_block_diagnostics_enabled", "cohort_calendar_max_bytes",
        "cohort_calendar_memory_safety_fraction", "cohort_calendar_memory_override_confirmed",
        "execution_backend", "initial_available_fraction", "prescribed_external_shear",
        "supported_external_shear_velocity_m_s", "transport_accuracy",
        "physical_window_admission_spec", "surface_creep_spec", "regional_slope_runtime",
        "fixed_base", "domain", "external_water_carry_enabled", "comsalt_native",
    ),
    _CONTEXT: (
        "geometry", "grain_classes", "mass_resolution_kg", "topographic_commit_spec",
        "avalanching_spec", "initial_available_fraction", "depth_update_rule",
        "record_exchange_history", "window_max_journal_records", "deep_chunk_encoding",
        "deep_overlay_max_bytes", "fixed_base", "domain",
    ),
})
# Exact owning module checks: only where the defining module was source-inspected.
_EXACT_OWNER = frozenset({_GEOMETRY, _SCHEDULER})
# Inspected pure native route-coherence constructor hook (no other constructor code admitted).
_OWNED_POST_INIT = types.MappingProxyType({_SCHEDULER: "SchedulerPhysicsConfig.__post_init__"})
_NO_POST_INIT = frozenset({_GEOMETRY})


def _fail(code, detail):
    raise oi.OriginalInputsError(code, detail)


def _current_rows():
    """Historical code-owned rows with the three reviewed replacements (append-only)."""
    rows, seen = [], set()
    for module, name, fields, enum in oi._TYPES:
        key = (module, name)
        if key in seen:
            _fail("current_profile_invalid", "duplicate historical registry row")
        seen.add(key)
        if key in _CURRENT_FIELDS:
            new = _CURRENT_FIELDS[key]
            if enum or len(new) <= len(fields) or tuple(new[: len(fields)]) != tuple(fields):
                _fail("current_profile_invalid", "current row is not historical + appended fields")
            rows.append((module, name, new, False))
        else:
            rows.append((module, name, tuple(fields), enum))
    if not set(_CURRENT_FIELDS) <= seen:
        _fail("current_profile_invalid", "reviewed replacement has no historical row")
    return tuple(rows)


_CURRENT_ROWS = _current_rows()

# Trusted module-load premise: retain the actual code-owned classes and their
# constructor hooks, rather than accepting a later same-name class substitution.
_HOOKS = ("__init__", "__new__", "__post_init__", "__setattr__")


def _canonical_rows():
    rows = {}
    for module, name, _, _ in _CURRENT_ROWS:
        owner = importlib.import_module(module)
        cls = getattr(owner, name)
        hooks = tuple((getattr(cls, key, None),
                       getattr(getattr(cls, key, None), "__code__", None)) for key in _HOOKS)
        rows[(module, name)] = (owner, cls, hooks)
    return types.MappingProxyType(rows)


_CANONICAL = _canonical_rows()


class _ScopeState:
    __slots__ = (
        "active",
        "bundle_root",
        "maple_digest",
        "masy_digest",
        "masy_root",
        "operation",
        "profile",
        "syrup_digest",
        "syrup_root",
        "thread",
    )


_STATE: contextvars.ContextVar = contextvars.ContextVar(
    "masy_dense_current_checkpoint_scope", default=None
)


class _FrozenRegistry(dict):
    """Read-only registry; mutation (e.g. the dynamic v2 capsule swap) is refused."""

    def _refuse(self, *args, **kwargs):
        _fail("profile_unsupported", "registry mutation / dynamic v2 is not in the current CPU codec profile")

    __setitem__ = __delitem__ = pop = popitem = clear = update = setdefault = __ior__ = _refuse

    def __copy__(self):
        self._refuse()

    def __reduce_ex__(self, protocol):
        self._refuse()


def _live_state():
    state = _STATE.get()
    if state is None:
        return None
    if (type(state) is not _ScopeState or state.active is not True
            or state.thread != threading.get_ident()):
        _fail("scope_invalid", "current codec scope is closed or belongs to another thread")
    return state


def _require_operation(state):
    if state.operation is not True:
        _fail("out_of_scope_call", "current codec registry is admitted only inside a scope operation")


def _scoped_registry():
    """Seam for `dense_original_inputs._registry`: None outside any scope (historical)."""
    state = _live_state()
    if state is None:
        return None
    _require_operation(state)
    return _build_registry(state)


def _scoped_context_fields():
    """Current physical-bridge fields only inside a source-bound scope operation."""
    state = _live_state()
    if state is None:
        return None
    _require_operation(state)
    return _CURRENT_FIELDS[_CONTEXT]


def _require_source_file(cls, state):
    owner = sys.modules.get(cls.__module__)
    path = getattr(owner, "__file__", None)
    if type(owner) is not types.ModuleType or type(path) is not str:
        _fail("source_profile", f"native class module is not a plain file module: {cls.__qualname__}")
    top = cls.__module__.split(".", 1)[0]
    root = {"maple": state.bundle_root, "maple_syrup": state.syrup_root,
            "masy": state.masy_root}.get(top)
    if root is None or not Path(path).resolve().is_relative_to(root):
        _fail("source_profile", f"native class is not from the authenticated source: {cls.__qualname__}")


def _require_owner(key, cls):
    module, name = key
    if cls.__qualname__ != name or (key in _EXACT_OWNER and cls.__module__ != module):
        _fail("type_refused", f"not the exact source-inspected owning class: {module}:{name}")
    if key == _CONTEXT and not cls.__module__.startswith("maple_syrup."):
        _fail("type_refused", "BedContext must be owned by the SYRUP package")
    hook = cls.__dict__.get("__post_init__")
    if key in _OWNED_POST_INIT:
        if (type(hook) is not types.FunctionType or hook.__qualname__ != _OWNED_POST_INIT[key]
                or hook.__module__ != module):
            _fail("type_refused", "native constructor hook is not the inspected owning-class hook")
    elif key in _NO_POST_INIT:
        if getattr(cls, "__post_init__", None) is not None:
            _fail("type_refused", f"unexpected constructor hook on {name}")
    elif getattr(cls, "__post_init__", None) is not None and (
            type(hook) is not types.FunctionType or hook.__qualname__ != name + ".__post_init__"
            or hook.__module__ != cls.__module__):
        _fail("type_refused", f"constructor hook is not defined by the owning class {name}")


def _build_registry(state):
    result = {}
    for module, name, fields, enum in _CURRENT_ROWS:
        cls = getattr(importlib.import_module(module), name)  # code-owned constants only
        tag = module + ":" + name
        owner, canonical, hooks = _CANONICAL[(module, name)]
        if sys.modules.get(module) is not owner or cls is not canonical:
            _fail("type_refused", f"canonical native class was rebound: {tag}")
        for key, (hook, code) in zip(_HOOKS, hooks, strict=True):
            actual = getattr(cls, key, None)
            if actual is not hook or getattr(actual, "__code__", None) is not code:
                _fail("type_refused", f"canonical constructor hook changed: {tag}.{key}")
        if not isinstance(cls, type):
            _fail("native_schema_changed", tag)
        _require_source_file(cls, state)
        if not enum and tuple(f.name for f in dataclasses.fields(cls)) != fields:
            _fail("native_schema_changed", tag)
        if (module, name) in _CURRENT_FIELDS:
            _require_owner((module, name), cls)
        result[tag] = (cls, fields, enum)
    return _FrozenRegistry(result)


def _authenticate(profile, codec_profile=CODEC_PROFILE):
    import maple_syrup
    from maple_syrup import native_case_profile as ncp
    from maple_syrup.provenance import source_tree_digest

    import masy

    if type(codec_profile) is not str or codec_profile not in _SOURCE_CONTRACTS:
        _fail("source_profile", "unknown closed CPU codec source contract")
    expected_syrup, profile_symbol, source_name, maple_commit, maple_digest = _SOURCE_CONTRACTS[codec_profile]
    if type(profile) is not ncp.NativeSourceProfile:
        _fail("source_profile", "a genuine sealed NativeSourceProfile is required")
    try:
        profile.recheck()  # authenticates the sealed record and cold re-verifies bundle + SYRUP tree
        name, commit = profile.profile, profile.maple_commit
        package, syrup = profile.package_digest, profile.syrup_package_digest
        device, target, syrup_root = profile.device_runtime_capability, profile.target, profile.syrup_package_root
    except ncp.NativeCaseProfileError as exc:
        raise oi.OriginalInputsError("source_profile", f"native source profile refused: {exc}") from exc
    if (getattr(ncp, profile_symbol, None) != source_name
            or name != source_name or device is not False or commit != maple_commit
            or package != maple_digest or syrup != expected_syrup):
        _fail("source_profile", f"profile is not the exact CPU source for {codec_profile}")
    actual_syrup = Path(maple_syrup.__file__).resolve().parent
    if (type(syrup_root) is not str or Path(syrup_root) != actual_syrup
            or not Path(ncp.__file__).resolve().is_relative_to(actual_syrup)):
        _fail("source_profile", "imported SYRUP package is not the authenticated package root")
    bundle = (Path(target) / "source" / "src" / "maple").resolve()
    maple = sys.modules.get("maple")
    if maple is None or Path(getattr(maple, "__file__", "") or "/").resolve() != bundle / "__init__.py":
        _fail("source_profile", "imported MAPLE package is not the authenticated bundle")
    state = _ScopeState()
    state.profile, state.thread, state.active, state.operation = profile, threading.get_ident(), True, False
    state.bundle_root, state.syrup_root = bundle, actual_syrup
    state.syrup_digest = expected_syrup
    state.maple_digest = maple_digest
    state.masy_root = Path(oi.__file__).resolve().parent
    if Path(masy.__file__).resolve() != state.masy_root / "__init__.py":
        _fail("source_profile", "imported MASY package and codec have different roots")
    state.masy_digest = source_tree_digest(state.masy_root).digest_sha256
    return state


def _recheck(state):
    from maple_syrup import native_case_profile as ncp
    from maple_syrup.provenance import source_tree_digest

    try:
        state.profile.recheck()
    except ncp.NativeCaseProfileError as exc:
        raise oi.OriginalInputsError("source_profile", f"source changed: {exc}") from exc
    if source_tree_digest(state.masy_root).digest_sha256 != state.masy_digest:
        _fail("source_profile", "MASY checkpoint source changed during the scope")


def _bind_source(identity):
    state = _live_state()
    if state is None:
        _fail("out_of_scope_call", "source binding requires an entered current codec scope")
    oi._source_identity(identity)
    if (identity["maple"] != state.maple_digest or identity["syrup"] != state.syrup_digest
            or identity["masy"] != state.masy_digest):
        _fail("source_identity", "record/expected source is not the authenticated current source")


def _require_route(cfg, ctx):
    from maple.aeolian.scheduler.state import SchedulerPhysicsConfig
    from maple_syrup.sediment_bed import BedContext

    if type(cfg) is not SchedulerPhysicsConfig or type(ctx) is not BedContext:
        _fail("profile_unsupported", "exact current native wind config and bed context required")
    c, x, missing = vars(cfg), vars(ctx), object()
    geometry = c.get("geometry", missing)
    detach = c.get("detachment_source", missing)
    mode = c.get("aeolian_process_mode", missing)
    if (any(c.get(k, missing) is not None
            for k in ("comsalt_native", "regional_slope_runtime", "fixed_base", "domain"))
            or c.get("external_water_carry_enabled", missing) is not False
            or c.get("hop_bins", None) is None
            or any(x.get(k, missing) is not None for k in ("fixed_base", "domain"))
            or x.get("geometry", missing) is not geometry
            or type(getattr(geometry, "surface_edge_policy", None)) is not str
            or geometry.surface_edge_policy != "follow_transport"
            or type(getattr(detach, "mode", None)) is not str or detach.mode != "aerodynamic"
            or type(getattr(mode, "mode", None)) is not str
            or mode.mode != "detachment_transport_deposition"):
        _fail("profile_unsupported", "only the bare aerodynamic DTD route (no COMSALT/regional/base/domain/carry)")


def _require_pack_route(pack):
    oi._layout(pack, oi.OriginalInputs, oi._ROOT_FIELDS)
    _require_route(getattr(pack.wind, "config", None), getattr(pack.capsule, "context", None))


def _require_runner_route(runner):
    from masy import dense_runner

    if type(runner) is not dense_runner.DenseRunner:
        _fail("runner_layout", "exact DenseRunner required")
    wind, bed = vars(runner).get("_wind"), vars(runner).get("_bed")
    _require_route(getattr(wind, "config", None), getattr(bed, "context", None))


class CurrentCheckpointScope:
    """Single-use, non-nested, thread-bound `with` scope; see module notes."""

    __slots__ = ("_profile", "_state", "_token", "_used")
    _codec_profile = CODEC_PROFILE

    def __init__(self, profile):
        self._profile, self._state, self._token, self._used = profile, None, None, False

    def __enter__(self):
        if self._used:
            _fail("scope_reuse", "a current codec scope is single-use")
        self._used = True
        if _STATE.get() is not None:
            _fail("scope_nested", "current codec scopes do not nest")
        state = _authenticate(self._profile, self._codec_profile)
        self._profile = None
        self._token = _STATE.set(state)
        self._state = state
        return self

    def __exit__(self, exc_type, exc, tb):
        state, token = self._state, self._token
        if state is None:
            return False
        if _live_state() is not state or state.operation:
            _fail("scope_invalid", "only the entering context may close an idle codec scope")
        # Reset first: a copied context has the same value but cannot reset this
        # context's token. A refused exit must not deactivate its actual owner.
        try:
            _STATE.reset(token)
        except ValueError as context_error:
            raise oi.OriginalInputsError("scope_invalid", "scope exit belongs to a different context") from context_error
        self._state = self._token = None
        state.active = False
        state.operation = False
        return False

    def _run(self, fn, *args, **kwargs):
        state = self._state
        if state is None or _STATE.get() is not state:
            _fail("out_of_scope_call", "scope operation outside its own entered scope")
        _live_state()
        if state.operation:
            _fail("scope_nested", "current codec operations do not nest")
        _recheck(state)
        state.operation = True
        operation_error = None
        try:
            result = fn(*args, **kwargs)
        except BaseException as exc:
            operation_error = exc
            raise
        finally:
            state.operation = False
            try:
                _recheck(state)
            except (OSError, ValueError) as changed:
                if operation_error is not None and not isinstance(operation_error, Exception):
                    operation_error.add_note("Post-operation source recheck also failed; retain artifacts "
                                             "for inspection because publication status may be uncertain.")
                    raise operation_error from changed
                failure = oi.OriginalInputsError("source_profile",
                    f"Post-operation source recheck failed: {changed}. Retain any written artifacts "
                    "for inspection; publication status may be uncertain and no result is accepted.")
                raise failure from (operation_error if operation_error is not None else changed)
        return result

    @property
    def source_identity(self):
        """Actual package content identities, never a caller-selected source alias."""
        if self._state is None or _live_state() is not self._state:
            _fail("out_of_scope_call", "source identity requires this entered scope")
        _recheck(self._state)
        return {"kind": "source_manifest_prototype", "maple": self._state.maple_digest,
                "syrup": self._state.syrup_digest, "masy": self._state.masy_digest}

    # --- original typed inputs (dense_original_inputs v1 wire, current native rows) ---
    def capture_original_inputs(self, runner, *, source_identity, limits=oi._DEFAULT_LIMITS):
        _bind_source(source_identity)
        _require_runner_route(runner)
        pack = self._run(oi.capture_original_inputs, runner, source_identity=source_identity, limits=limits)
        _require_pack_route(pack)
        _bind_source(pack.source_identity)
        return pack

    def validate_original_inputs(self, pack, *, limits=oi._DEFAULT_LIMITS):
        _require_pack_route(pack)
        _bind_source(pack.source_identity)
        return self._run(oi.validate_original_inputs, pack, limits=limits)

    def save_original_inputs(self, path, pack, *, limits=oi._DEFAULT_LIMITS):
        _require_pack_route(pack)
        _bind_source(pack.source_identity)
        return self._run(oi.save_original_inputs, path, pack, limits=limits)

    def load_original_inputs(self, path, *, expected_manifest_sha256, expected_source_identity,
                             limits=oi._DEFAULT_LIMITS):
        _bind_source(expected_source_identity)
        pack = self._run(oi.load_original_inputs, path, expected_manifest_sha256=expected_manifest_sha256,
                         expected_source_identity=expected_source_identity, limits=limits)
        _require_pack_route(pack)
        _bind_source(pack.source_identity)
        return pack

    # --- passive boundary wrapper (dense_runner_checkpoint v1) ---
    def pack_boundary_physical(self, bed, mobile_state, config, identity, *, inputs, max_bytes):
        from masy import dense_checkpoint as bridge

        if type(identity) is not dict:
            _fail("source_identity", "physical caller identity must be a plain dictionary")
        _bind_source(identity.get("source_identity"))
        _require_route(config, getattr(bed, "context", None))
        return self._run(bridge.pack_boundary_physical, bed, mobile_state, config, identity,
                         inputs=inputs, max_bytes=max_bytes)

    def load_boundary_physical(self, path, config, expected_identity, *, inputs, max_bytes):
        from masy import dense_checkpoint as bridge

        if type(expected_identity) is not dict or type(expected_identity.get("caller")) is not dict:
            _fail("source_identity", "physical expected identity must bind its caller source")
        _bind_source(expected_identity["caller"].get("source_identity"))
        _require_route(config, getattr(inputs, "context", None))
        return self._run(bridge.load_boundary_physical, path, config, expected_identity,
                         inputs=inputs, max_bytes=max_bytes)

    def save_passive_boundary(self, path, runner, *, artifact_root, originals, genesis, physical,
                              source_identity, environment_sha256, limits=None):
        from masy import dense_runner_checkpoint as rc

        _bind_source(source_identity)
        _require_runner_route(runner)
        extra = {} if limits is None else {"limits": limits}
        return self._run(rc.save_passive_boundary, path, runner, artifact_root=artifact_root,
                         originals=originals, genesis=genesis, physical=physical,
                         source_identity=source_identity, environment_sha256=environment_sha256, **extra)

    def prepare_passive_boundary(self, path, *, artifact_root, expected_manifest_sha256,
                                 expected_source_identity, expected_environment_sha256, limits=None):
        from masy import dense_runner_checkpoint as rc

        _bind_source(expected_source_identity)
        extra = {} if limits is None else {"limits": limits}
        prepared = self._run(rc.prepare_passive_boundary, path, artifact_root=artifact_root,
                         expected_manifest_sha256=expected_manifest_sha256,
                         expected_source_identity=expected_source_identity,
                         expected_environment_sha256=expected_environment_sha256, **extra)
        _require_runner_route(prepared._PreparedBoundary__owner)
        return prepared


def current_checkpoint_scope(profile):
    """Explicit opt-in: `with current_checkpoint_scope(profile) as scope: scope.save_...`."""
    return CurrentCheckpointScope(profile)


__all__ = [
    "CODEC_PROFILE",
    "MAPLE_COMMIT",
    "MAPLE_PACKAGE_DIGEST",
    "SOURCE_PROFILE_NAME",
    "SYRUP_PACKAGE_DIGEST",
    "CurrentCheckpointScope",
    "current_checkpoint_scope",
]
