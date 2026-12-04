"""Run-specific donor admission on the original accepted-restart source pair.

The native surface kernels and MAPLE source are unchanged. The distinct pin
admits only the independently checked Dense donor compatibility backport, and
leaves the old explicit-off restart and sequential profiles intact.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

from masy import sequential_terrain_cuda as sequential

PROFILE = "masy.sequential_bare_terrain.donor_restart.cuda.v1"
# Exact compatibility candidate; physical qualification is recorded separately.
SYRUP_PACKAGE_SHA256 = "53b5e09acc6080eb80000790567faf513916ded37b449d2ead2c052b76b0e6f8"
SequentialWindOccurrence = sequential.SequentialWindOccurrence


def _source(source, admission):
    return sequential._source_for_digest(source, admission, SYRUP_PACKAGE_SHA256)


def _sources():
    here = Path(__file__).resolve()
    return {**sequential._sources(), here.name: hashlib.sha256(here.read_bytes()).hexdigest()}


class DonorRestartSequentialWindExecutor(sequential.SequentialTerrainWindExecutor):
    profile = PROFILE
    _source_identity = staticmethod(_source)
    _wrapper_identity = staticmethod(_sources)


def prepare_sequential_wind_cuda(source, admission, context, *, limits, policy, block_observer=None):
    return sequential._prepare_sequential_wind_cuda(source, admission, context, limits=limits,
        policy=policy, block_observer=block_observer, executor_class=DonorRestartSequentialWindExecutor)
