"""Separate exact source pin for the qualified pond-transport numerical repair."""
from __future__ import annotations

import hashlib
from pathlib import Path
import re

from masy import paired_current_wind as current
from masy import sequential_terrain_cuda as sequential

PROFILE = "masy.sequential_bare_terrain.transport_balance_20261211.cuda.v1"
# Exact complete package frozen by the owning native writer. Source identity
# alone does not establish actual CUDA or coupled-run qualification.
SYRUP_PACKAGE_SHA256 = "ede26f3cf29e59e7bfe9e0df477db4028d351229906115a15aef5ae37fe4f6b5"
SequentialWindOccurrence = sequential.SequentialWindOccurrence


def require_release_pin():
    if (type(SYRUP_PACKAGE_SHA256) is not str
            or re.fullmatch(r"[0-9a-f]{64}", SYRUP_PACKAGE_SHA256) is None
            or SYRUP_PACKAGE_SHA256 == "0" * 64):
        raise RuntimeError("transport-balance numerical source is not release-pinned")


def _source(source, admission):
    require_release_pin()
    return sequential._source_for_pair(source, admission, SYRUP_PACKAGE_SHA256,
        maple_commit=current.MAPLE_COMMIT, maple_package_sha256=current.MAPLE_PACKAGE_SHA256,
        native_profile=current.NATIVE_PROFILE)


def _sources():
    here = Path(__file__).resolve()
    return {**current._sources(), here.name: hashlib.sha256(here.read_bytes()).hexdigest()}


class TransportBalanceSequentialWindExecutor(current.CurrentSequentialWindExecutor):
    profile = PROFILE
    _source_identity = staticmethod(_source)
    _wrapper_identity = staticmethod(_sources)


def prepare_sequential_wind_cuda(source, admission, context, *, limits, policy, block_observer=None):
    return sequential._prepare_sequential_wind_cuda(source, admission, context, limits=limits,
        policy=policy, block_observer=block_observer, executor_class=TransportBalanceSequentialWindExecutor)
