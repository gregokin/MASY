"""Sequential bare-terrain wind execution with the native terrain CUDA engine.

This profile has no calendar or daily vegetation transaction. It reuses the
qualified native wind executor, including its staging, finalizer and budgets.
"""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
import hashlib
from pathlib import Path

from masy import daily_wind as dw
from masy import daily_terrain_cuda as terrain
from masy.daily_csv import parse_wind_yaml
from masy.gpu_contract import GpuPolicy, footprint

PROFILE = "masy.sequential_bare_terrain.cuda.v1"
MAPLE_COMMIT = terrain.MAPLE_COMMIT
MAPLE_PACKAGE_SHA256 = terrain.MAPLE_PACKAGE_SHA256
# This separate frontier is pinned only after independent source acceptance.
SYRUP_PACKAGE_SHA256 = "c9b234b776d6a25749d054fdab9bdbd1b1b3aafaae2f5c0ec0672998f04f34e4"


@dataclass(frozen=True)
class SequentialWindOccurrence:
    index: int
    occurrence_id: str
    occurrence_sha256: str
    reference: str
    sha256: str
    blocks: tuple

    @classmethod
    def read(cls, path, *, index, occurrence_id):
        path = Path(path)
        if (type(index) is not int or index < 0 or type(occurrence_id) is not str
                or not occurrence_id or len(occurrence_id) > 128 or path.is_symlink()
                or not path.is_file() or path.stat().st_size > 1 << 20):
            raise ValueError("bounded real wind file, index and occurrence identity required")
        raw = path.read_bytes()
        if len(raw) > 1 << 20:
            raise ValueError("wind file grew beyond its read cap")
        sha = hashlib.sha256(raw).hexdigest()
        blocks = parse_wind_yaml(raw)
        identity = dw._json(dict(index=index, occurrence_id=occurrence_id, sha256=sha,
                                 blocks=[b.record() for b in blocks]))
        return cls(index, occurrence_id, hashlib.sha256(identity.encode()).hexdigest(),
                   path.name, sha, blocks)

    @property
    def declared_duration_s(self):
        return float(sum((Fraction(b.duration_s) for b in self.blocks), Fraction(0)))

    def record(self):
        return dict(index=self.index, occurrence_id=self.occurrence_id,
                    occurrence_sha256=self.occurrence_sha256, reference=self.reference,
                    sha256=self.sha256, blocks=[b.record() for b in self.blocks])


def _sources():
    root = Path(__file__).resolve().parent
    return {**terrain._sources(), "sequential_terrain_cuda.py":
            hashlib.sha256((root / "sequential_terrain_cuda.py").read_bytes()).hexdigest()}


def _source(source, admission):
    return _source_for_digest(source, admission, SYRUP_PACKAGE_SHA256)


def _source_for_digest(source, admission, syrup_package_sha256):
    return _source_for_pair(source, admission, syrup_package_sha256,
        maple_commit=MAPLE_COMMIT, maple_package_sha256=MAPLE_PACKAGE_SHA256,
        native_profile=None)


def _source_for_pair(source, admission, syrup_package_sha256, *, maple_commit,
                     maple_package_sha256, native_profile):
    from maple_syrup import native_case_profile as ncp
    if type(source) is not ncp.NativeSourceProfile or type(admission) is not ncp.NativeCaseAdmission:
        raise dw.DailyWindError("native_source", "genuine native terrain source and admission required")
    source.recheck()
    admission.recheck()
    expected_profile = ncp.TERRAIN_CUDA_PROFILE_NAME if native_profile is None else native_profile
    if (syrup_package_sha256 == "0" * 64 or not source.device_runtime_capability
            or source.profile != expected_profile
            or admission.profile_name != source.profile or source.maple_commit != maple_commit
            or source.package_digest != maple_package_sha256
            or source.syrup_package_digest != syrup_package_sha256
            or admission.bundle_id != source.bundle_id
            or admission.package_digest != source.package_digest
            or admission.syrup_package_digest != source.syrup_package_digest):
        raise dw.DailyWindError("native_source", "exact separately qualified sequential CUDA source pair required")
    return dict(profile=source.profile, maple_commit=source.maple_commit,
                maple_package=source.package_digest, syrup_package=source.syrup_package_digest,
                bundle_id=source.bundle_id, case_sha256=admission.case_identity_sha256,
                latitude=None if admission.latitude_deg is None else admission.latitude_binding())


class SequentialTerrainWindExecutor(terrain.TerrainCudaWindExecutor):
    profile = PROFILE
    _source_identity = staticmethod(_source)
    _wrapper_identity = staticmethod(_sources)

    def _check_occurrence(self, occurrence):
        if type(occurrence) is not SequentialWindOccurrence:
            raise dw.DailyWindError("occurrence", "parsed sequential wind occurrence required")

    def _observe_block(self, state, index):
        if self._block_observer is not None:
            self._block_observer(state.physical, index)


def prepare_sequential_wind_cuda(source, admission, context, *, limits, policy, block_observer=None):
    """Admit explicit engineering caps without changing the native case's laws."""
    return _prepare_sequential_wind_cuda(source, admission, context, limits=limits, policy=policy,
        block_observer=block_observer, executor_class=SequentialTerrainWindExecutor)


def _prepare_sequential_wind_cuda(source, admission, context, *, limits, policy, block_observer,
                                  executor_class):
    import numpy as np
    from maple.core.backend import to_device_tree
    if (type(limits) is not dw.DailyWindLimits or type(policy) is not GpuPolicy
            or (block_observer is not None and not callable(block_observer))):
        raise dw.DailyWindError("limits", "explicit caps, CUDA policy and optional diagnostic callback required")
    cp = policy.gate()
    facts = executor_class._source_identity(source, admission)
    n = dw._native()
    if type(context) is not n.BedContext:
        raise dw.DailyWindError("context", "genuine native BedContext required")
    cfg = admission.compiled.config
    for mine, theirs in ((context.geometry, cfg.geometry), (context.grain_classes, cfg.grain_classes),
                         (context.avalanching_spec, cfg.avalanching),
                         (context.topographic_commit_spec, cfg.topographic_commit)):
        if not dw._same(mine, theirs):
            raise dw.DailyWindError("context", "native context differs from admitted case")
    g, fraction = context.geometry, context.initial_available_fraction
    if (cfg.execution.backend not in ("cupy", "cuda") or cfg.water_coupling.enabled
            or cfg.prescribed_external_shear.enabled or cfg.aeolian_process_mode.mode != dw.SUPPORTED_WIND_MODE
            or context.depth_update_rule != "constant_depth"
            or context.mass_resolution_kg != cfg.numerics.mass_resolution_kg
            or g.nx * g.ny > limits.max_cells or type(fraction) is not cp.ndarray
            or fraction.dtype != cp.float64
            or fraction.shape != (g.ny, g.nx, len(context.grain_classes.classes))
            or not bool(cp.isfinite(fraction).all())):
        raise dw.DailyWindError("unsupported_profile", "case/backend/context exceeds sequential terrain profile")
    terrain_identity = terrain._terrain_record(context, admission.compiled)
    h, d = footprint(admission.compiled.threshold_modifier_state)
    policy.admit(h + (4 << 20), d + h + fraction.nbytes, "sequential wind static placement")
    threshold = to_device_tree(admission.compiled.threshold_modifier_state, cp)
    identity = dict(profile=executor_class.profile, source=facts, wrapper_sources=executor_class._wrapper_identity(), limits=limits.as_record(),
                    policy=policy.record(), config=dw._sha(dw._canonical(np, cfg, "config")),
                    prescribed_sha256=dw._prescribed_digest(admission.compiled), terrain=terrain_identity)
    result = executor_class(source, admission, context, limits, policy, threshold,
                                          fraction.copy(), identity)
    result._block_observer = block_observer
    return result
