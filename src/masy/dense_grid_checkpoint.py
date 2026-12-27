"""Fresh bare CPU codecs for MAPLE's reduced grid-current source update.

This explicit source contract shares the bounded native/typed/passive codecs.
Historical factories retain their exact pairs. No old-record migration,
active-event resume, growing, fixed-bed, windowed, GPU or production continuation
qualification is granted by a fresh passive-boundary round trip.
"""
from masy.dense_current_checkpoint import (
    GRID_CODEC_PROFILE,
    GRID_MAPLE_COMMIT,
    GRID_MAPLE_PACKAGE_DIGEST,
    GRID_SYRUP_PACKAGE_DIGEST,
    CurrentCheckpointScope,
)

CODEC_PROFILE = GRID_CODEC_PROFILE
MAPLE_COMMIT = GRID_MAPLE_COMMIT
MAPLE_PACKAGE_DIGEST = GRID_MAPLE_PACKAGE_DIGEST
SYRUP_PACKAGE_DIGEST = GRID_SYRUP_PACKAGE_DIGEST


class GridCheckpointScope(CurrentCheckpointScope):
    """Opt-in exact source pair; inherited native, CPU and lifecycle guards apply."""

    __slots__ = ()
    _codec_profile = CODEC_PROFILE


def grid_checkpoint_scope(profile):
    return GridCheckpointScope(profile)


__all__ = ["CODEC_PROFILE", "MAPLE_COMMIT", "MAPLE_PACKAGE_DIGEST", "SYRUP_PACKAGE_DIGEST",
           "GridCheckpointScope", "grid_checkpoint_scope"]
