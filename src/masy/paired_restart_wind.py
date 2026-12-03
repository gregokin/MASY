"""Explicit source binding of accepted-boundary restart to the native wind path.

The old sequential profile retains its old native source-pair pin. This named
profile reuses its executor/preparation with only a separately qualified SYRUP
interface package; native transport and numerical settings are unchanged.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

from masy import sequential_terrain_cuda as sequential

PROFILE = 'masy.sequential_bare_terrain.accepted_restart.cuda.v1'
SYRUP_PACKAGE_SHA256 = '42815baa941ce14d82334ed1c38efbec26076a1dd978e761ae5b2d723bbaabee'
SequentialWindOccurrence = sequential.SequentialWindOccurrence


def _source(source, admission):
    return sequential._source_for_digest(source, admission, SYRUP_PACKAGE_SHA256)


def _sources():
    here = Path(__file__).resolve()
    return {**sequential._sources(), here.name: hashlib.sha256(here.read_bytes()).hexdigest()}


class RestartSequentialWindExecutor(sequential.SequentialTerrainWindExecutor):
    profile = PROFILE
    _source_identity = staticmethod(_source)
    _wrapper_identity = staticmethod(_sources)


def prepare_sequential_wind_cuda(source, admission, context, *, limits, policy, block_observer=None):
    return sequential._prepare_sequential_wind_cuda(source, admission, context, limits=limits,
        policy=policy, block_observer=block_observer, executor_class=RestartSequentialWindExecutor)
