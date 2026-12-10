"""Separate exact source pair for the explicit shallow-basal experiment.

All native wind execution is inherited. Historical source pins remain unchanged.
The new owning-SYRUP package must be independently qualified before publication.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

from masy import paired_current_wind as current
from masy import sequential_terrain_cuda as sequential

PROFILE = "masy.sequential_bare_terrain.shallow_basal_20261207.cuda.v1"
SYRUP_PACKAGE_SHA256 = "440c4444dcc8f6f715771a00871ade44c9d68d182df1c482ff30a5bec2db29a4"
SequentialWindOccurrence = sequential.SequentialWindOccurrence


def _source(source, admission):
    return sequential._source_for_pair(source, admission, SYRUP_PACKAGE_SHA256,
        maple_commit=current.MAPLE_COMMIT, maple_package_sha256=current.MAPLE_PACKAGE_SHA256,
        native_profile=current.NATIVE_PROFILE)


def _sources():
    here = Path(__file__).resolve()
    return {**current._sources(), here.name: hashlib.sha256(here.read_bytes()).hexdigest()}


class ShallowSequentialWindExecutor(current.CurrentSequentialWindExecutor):
    profile = PROFILE
    _source_identity = staticmethod(_source)
    _wrapper_identity = staticmethod(_sources)


def prepare_sequential_wind_cuda(source, admission, context, *, limits, policy, block_observer=None):
    return sequential._prepare_sequential_wind_cuda(source, admission, context, limits=limits,
        policy=policy, block_observer=block_observer, executor_class=ShallowSequentialWindExecutor)
