"""Fresh bare CPU codecs for committed reconciled SYRUP c3dd / MAPLE 4b90.

Shares the existing bounded native/typed/passive codecs and exact field registry.
Only the separately named source contract differs. Historical factories and
records remain strict. No old-record migration, active-event, planar coupled,
growing, windowed, GPU or production continuation qualification is granted.
"""
from masy.dense_current_checkpoint import (
    RECONCILED_CODEC_PROFILE,
    RECONCILED_SYRUP_PACKAGE_DIGEST,
    CurrentCheckpointScope,
)

CODEC_PROFILE = RECONCILED_CODEC_PROFILE
SYRUP_PACKAGE_DIGEST = RECONCILED_SYRUP_PACKAGE_DIGEST


class ReconciledCheckpointScope(CurrentCheckpointScope):
    """Explicit opt-in to the exact reconciled source pair; inherited guards apply."""

    __slots__ = ()
    _codec_profile = CODEC_PROFILE


def reconciled_checkpoint_scope(profile):
    return ReconciledCheckpointScope(profile)


__all__ = ["CODEC_PROFILE", "SYRUP_PACKAGE_DIGEST", "ReconciledCheckpointScope", "reconciled_checkpoint_scope"]
