"""Exact source pin of the full-depth water-1 timing continuation. Executes no wind.

The timing scope starts from the accepted wind-1 boundary and stops after the
accepted water-1 boundary. This adapter therefore only authenticates the exact
native source pair during cold setup (the same native water functions as the
active current solver source) and refuses every wind execution. Old adapters
and their pins are untouched.
"""
from __future__ import annotations

import hashlib
from pathlib import Path
import re

from masy import daily_wind as dw
from masy import paired_current_wind as current
from masy import sequential_terrain_cuda as sequential

PROFILE = "masy.sequential_bare_terrain.full_depth_water1_timing_20261215.cuda.v1"
# The original full-depth package and the accepted current solver package. Neither
# may be this pin: the timing package is the accepted current solver source plus
# ONLY the extended explicit migration helper, so its digest is a third value.
OLD_FULL_DEPTH_SYRUP_PACKAGE_SHA256 = current.SYRUP_PACKAGE_SHA256
ACCEPTED_SOLVER_SYRUP_PACKAGE_SHA256 = "ede26f3cf29e59e7bfe9e0df477db4028d351229906115a15aef5ae37fe4f6b5"
# Exact complete 201-file package, computed by Root from the owning native writer
# after the reviewed migration-helper extension. Zeros are a refusal, never a wildcard.
SYRUP_PACKAGE_SHA256 = "69f184c5c6a3dd3f0f2edc4d5fdeb688ab36bcf60221f71446153674b4ee91bf"
SequentialWindOccurrence = sequential.SequentialWindOccurrence


def require_release_pin():
    pin = SYRUP_PACKAGE_SHA256
    if (type(pin) is not str or re.fullmatch(r"[0-9a-f]{64}", pin) is None or pin == "0" * 64
            or pin in (OLD_FULL_DEPTH_SYRUP_PACKAGE_SHA256, ACCEPTED_SOLVER_SYRUP_PACKAGE_SHA256)):
        raise RuntimeError("full-depth water-1 timing source is not release-pinned to its own exact package")
    return pin


def _source(source, admission):
    return sequential._source_for_pair(source, admission, require_release_pin(),
        maple_commit=current.MAPLE_COMMIT, maple_package_sha256=current.MAPLE_PACKAGE_SHA256,
        native_profile=current.NATIVE_PROFILE)


def _sources():
    here = Path(__file__).resolve()
    return {**current._sources(), here.name: hashlib.sha256(here.read_bytes()).hexdigest()}


class FullDepthWater1TimingWindExecutor(current.CurrentSequentialWindExecutor):
    """Source/case identity only. The timing scope contains no wind block."""
    profile = PROFILE
    _source_identity = staticmethod(_source)
    _wrapper_identity = staticmethod(_sources)

    def execute(self, *args, **kwargs):
        raise dw.DailyWindError("scope", "the full-depth water-1 timing scope never executes a wind event")

    def execute_finalized(self, *args, **kwargs):
        raise dw.DailyWindError("scope", "the full-depth water-1 timing scope never executes a wind event")


def prepare_sequential_wind_cuda(source, admission, context, *, limits, policy, block_observer=None):
    return sequential._prepare_sequential_wind_cuda(source, admission, context, limits=limits,
        policy=policy, block_observer=block_observer, executor_class=FullDepthWater1TimingWindExecutor)
