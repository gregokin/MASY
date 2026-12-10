"""Separately pinned manual/calibrated terrain wind; native transport is reused."""
from __future__ import annotations

import hashlib
from pathlib import Path

from masy import sequential_terrain_cuda as sequential

PROFILE = "masy.sequential_bare_terrain.latest_20261210.cuda.v1"
NATIVE_PROFILE = "native_maple_terrain_20261210_case_latitude_cuda_v1"
MAPLE_COMMIT = '2ff2477f558df85ca74cc347a3cd52bb1caf039f'
MAPLE_PACKAGE_SHA256 = '24f9beb1c490cadadeedc89bd0155d3e2b8f7768e262b8b27e9a170d9cbeee5e'
SYRUP_PACKAGE_SHA256 = 'ea722e18e77e57b7ed32a21f445f073ba5d453469e15b55378bc714f7e593cd3'
SequentialWindOccurrence = sequential.SequentialWindOccurrence


def parameter_identity(config):
    """Native signature, including its validation, without a second parameter schema."""
    from maple.aeolian.detachment.reduced_continuation import reduced_parameter_signature
    if config.detachment_source.mode != "reduced":
        raise sequential.dw.DailyWindError("unsupported_profile", "this parameter profile requires detachment_source.mode: reduced")
    return reduced_parameter_signature(config.reduced_detachment, config.detachment_source.mode)


def _source(source, admission):
    return sequential._source_for_pair(source, admission, SYRUP_PACKAGE_SHA256,
        maple_commit=MAPLE_COMMIT, maple_package_sha256=MAPLE_PACKAGE_SHA256,
        native_profile=NATIVE_PROFILE)


def _sources():
    here = Path(__file__).resolve()
    return {**sequential._sources(), here.name: hashlib.sha256(here.read_bytes()).hexdigest()}


class LatestSequentialWindExecutor(sequential.SequentialTerrainWindExecutor):
    profile = PROFILE
    _source_identity = staticmethod(_source)
    _wrapper_identity = staticmethod(_sources)

    def _scheduler_config(self, n, record):
        config = super()._scheduler_config(n, record)
        if parameter_identity(config) != parameter_identity(self._admission.compiled.config):
            raise sequential.dw.DailyWindError("native_config", "scheduler changed admitted reduced parameters")
        return config

    def _publish_boundary(self, n, config, bed, final, end, *, work, external_reserve_bytes):
        if final.state.physical.reduced_wind_activity is not None:
            raise sequential.dw.DailyWindError("incomplete", "native finalizer retained reduced-wind activity across the event boundary")
        return super()._publish_boundary(n, config, bed, final, end, work=work,
                                         external_reserve_bytes=external_reserve_bytes)

    def _receipt_metadata(self, config, accounting):
        from maple.aeolian.scheduler.accounting import reduced_source_evidence_record
        model_sha = next(sha for name, _path, sha, _size in self._admission.files if name == "model.yaml")
        return {"reduced_source_evidence": reduced_source_evidence_record(config, accounting,
            parameter_file_sha256=model_sha, case_identity_sha256=self._admission.case_identity_sha256)}


def prepare_sequential_wind_cuda(source, admission, context, *, limits, policy, block_observer=None):
    _source(source, admission)
    parameter_identity(admission.compiled.config)
    return sequential._prepare_sequential_wind_cuda(source, admission, context, limits=limits,
        policy=policy, block_observer=block_observer, executor_class=LatestSequentialWindExecutor)
