"""Separately pinned current-source terrain wind; native transport is reused."""
from __future__ import annotations

import hashlib
from pathlib import Path

from masy import sequential_terrain_cuda as sequential

PROFILE = "masy.sequential_bare_terrain.current_20261203.cuda.v1"
NATIVE_PROFILE = "native_maple_terrain_20261203_case_latitude_cuda_v1"
MAPLE_COMMIT = 'cac231e92ce963ee749a413be50ae8fd5d0c1e2c'
MAPLE_PACKAGE_SHA256 = 'a73ff6e6946d8ff4d7c0b0998c02ae6ce3d9a94da5c0086cdb1afdc9d79f61bc'
SYRUP_PACKAGE_SHA256 = '555ba7405e7e237bd90ef68425001701f059f10489eeaea643eccdd71a0799f8'
SequentialWindOccurrence = sequential.SequentialWindOccurrence


def _source(source, admission):
    return sequential._source_for_pair(source, admission, SYRUP_PACKAGE_SHA256,
        maple_commit=MAPLE_COMMIT, maple_package_sha256=MAPLE_PACKAGE_SHA256,
        native_profile=NATIVE_PROFILE)


def _sources():
    here = Path(__file__).resolve()
    return {**sequential._sources(), here.name: hashlib.sha256(here.read_bytes()).hexdigest()}


class CurrentSequentialWindExecutor(sequential.SequentialTerrainWindExecutor):
    profile = PROFILE
    _source_identity = staticmethod(_source)
    _wrapper_identity = staticmethod(_sources)


def prepare_sequential_wind_cuda(source, admission, context, *, limits, policy, block_observer=None):
    return sequential._prepare_sequential_wind_cuda(source, admission, context, limits=limits,
        policy=policy, block_observer=block_observer, executor_class=CurrentSequentialWindExecutor)
