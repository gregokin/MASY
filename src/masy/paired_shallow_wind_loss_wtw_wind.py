"""Separate owning source pin for the optional shallow wind-water-loss profile.

The frozen owning native-core source digest is bound explicitly. Source binding
does not establish physical qualification; independent acceptance remains pending.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

from masy import paired_current_wind as current
from masy import sequential_terrain_cuda as sequential

PROFILE = "masy.sequential_bare_terrain.shallow_wind_loss_20261210.cuda.v1"
SYRUP_PACKAGE_SHA256 = "39b04d8aaa829c9f8c72394540085f7927a17f646b6a5e1f58801c5af0396726"
SequentialWindOccurrence = sequential.SequentialWindOccurrence


def _source(source, admission):
    return sequential._source_for_pair(source, admission, SYRUP_PACKAGE_SHA256,
        maple_commit=current.MAPLE_COMMIT, maple_package_sha256=current.MAPLE_PACKAGE_SHA256,
        native_profile=current.NATIVE_PROFILE)


def _sources():
    here = Path(__file__).resolve()
    return {**current._sources(), here.name: hashlib.sha256(here.read_bytes()).hexdigest()}


class ShallowWindLossSequentialWindExecutor(current.CurrentSequentialWindExecutor):
    profile = PROFILE
    _source_identity = staticmethod(_source)
    _wrapper_identity = staticmethod(_sources)


def prepare_sequential_wind_cuda(source, admission, context, *, limits, policy, block_observer=None):
    return sequential._prepare_sequential_wind_cuda(source, admission, context, limits=limits,
        policy=policy, block_observer=block_observer, executor_class=ShallowWindLossSequentialWindExecutor)
