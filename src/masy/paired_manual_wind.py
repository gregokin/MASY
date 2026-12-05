"""Separately pinned manual/calibrated terrain wind; native transport is reused."""
from __future__ import annotations

import hashlib
from pathlib import Path

from masy import sequential_terrain_cuda as sequential

PROFILE = "masy.sequential_bare_terrain.manual_20261205.cuda.v1"
NATIVE_PROFILE = "native_maple_terrain_20261205_case_latitude_cuda_v1"
MAPLE_COMMIT = '19b6836bf703ab459b4adf39ec03ad0901e0a13e'
MAPLE_PACKAGE_SHA256 = '89034bcb204de556c75516523eff8d63c4766dcf699cc27b99f7bfecce847de7'
SYRUP_PACKAGE_SHA256 = '9f7be50f362b41ebbc7bd0a652a059abd45150a699271c575bd90d91236d3414'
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


class ManualSequentialWindExecutor(sequential.SequentialTerrainWindExecutor):
    profile = PROFILE
    _source_identity = staticmethod(_source)
    _wrapper_identity = staticmethod(_sources)

    def _scheduler_config(self, n, record):
        config = super()._scheduler_config(n, record)
        if parameter_identity(config) != parameter_identity(self._admission.compiled.config):
            raise sequential.dw.DailyWindError("native_config", "scheduler changed admitted reduced parameters")
        return config

    def _receipt_metadata(self, config, accounting):
        from maple.aeolian.scheduler.accounting import reduced_source_evidence_record
        model_sha = next(sha for name, _path, sha, _size in self._admission.files if name == "model.yaml")
        return {"reduced_source_evidence": reduced_source_evidence_record(config, accounting,
            parameter_file_sha256=model_sha, case_identity_sha256=self._admission.case_identity_sha256)}


def prepare_sequential_wind_cuda(source, admission, context, *, limits, policy, block_observer=None):
    _source(source, admission)
    parameter_identity(admission.compiled.config)
    return sequential._prepare_sequential_wind_cuda(source, admission, context, limits=limits,
        policy=policy, block_observer=block_observer, executor_class=ManualSequentialWindExecutor)
