"""Separate numerical-source pin; old shallow wind-loss adapters are untouched."""
from __future__ import annotations

import hashlib
from pathlib import Path

from masy import paired_current_wind as current
from masy import sequential_terrain_cuda as sequential

PROFILE = "masy.sequential_bare_terrain.tiny_soil_wind_loss_20261210.cuda.v1"
# Exact owning 201-file numerical repair plus explicit migration module.
# This source pin does not itself establish physical migration qualification.
SYRUP_PACKAGE_SHA256 = "1f799d71b740e27d2247fb1aa29bfd924d02d2de4575d5d8ad6e75642e912f8d"
SequentialWindOccurrence = sequential.SequentialWindOccurrence


def _source(source, admission):
    if type(SYRUP_PACKAGE_SHA256) is not str or len(SYRUP_PACKAGE_SHA256) != 64:
        raise RuntimeError("numerical-source adapter is not yet release-pinned")
    return sequential._source_for_pair(source, admission, SYRUP_PACKAGE_SHA256,
        maple_commit=current.MAPLE_COMMIT, maple_package_sha256=current.MAPLE_PACKAGE_SHA256,
        native_profile=current.NATIVE_PROFILE)


def _sources():
    here = Path(__file__).resolve()
    return {**current._sources(), here.name: hashlib.sha256(here.read_bytes()).hexdigest()}


class TinySoilWindLossSequentialWindExecutor(current.CurrentSequentialWindExecutor):
    profile = PROFILE
    _source_identity = staticmethod(_source)
    _wrapper_identity = staticmethod(_sources)


def prepare_sequential_wind_cuda(source, admission, context, *, limits, policy, block_observer=None):
    return sequential._prepare_sequential_wind_cuda(source, admission, context, limits=limits,
        policy=policy, block_observer=block_observer, executor_class=TinySoilWindLossSequentialWindExecutor)
