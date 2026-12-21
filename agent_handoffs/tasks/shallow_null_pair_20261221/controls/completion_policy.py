"""Native completion parameters by declared water event; no physical update law."""
from dataclasses import asdict, replace
import hashlib
import math

REVISION = 'masy.shallow_null_event_completion.v1'
MAXIMA = {'water_1': 1e-4, 'water_2': 2e-4}
EVENT_POLICY = {'wind_1':'water_1', 'water_1':'water_1', 'wind_2':'water_1', 'water_2':'water_2'}
MEAN = 1e-4 / 300


def build(base, mask, geometry, *, plan_sha256):
    import numpy as np
    from maple_syrup.pond_event import PondCompletionPolicy
    if type(base) is not PondCompletionPolicy:
        raise TypeError('actual native PondCompletionPolicy required')
    base.validated()
    if base.max_depth_m != 1e-8 or base.surface_volume_m3 != 1e-6:
        raise ValueError('only the original native excess-water policy is admitted')
    if (type(mask) is not np.ndarray or mask.dtype != np.bool_ or mask.ndim != 2
        or mask.shape != (geometry.ny, geometry.nx)):
        raise ValueError('actual validated host mask required')
    dx, dy = float(geometry.dx_m), float(geometry.dy_m)
    count = int(np.count_nonzero(mask)); area = count * dx * dy
    if not (dx == dy and math.isfinite(area) and area > 0 and dx > 0 and count > 0):
        raise ValueError('finite nonempty square-cell footprint required')
    if not (type(plan_sha256) is str and len(plan_sha256) == 64
            and all(x in '0123456789abcdef' for x in plan_sha256)):
        raise ValueError('sealed plan digest required')
    policies = {event: replace(base, max_depth_m=maximum, surface_volume_m3=MEAN * area).validated()
                for event, maximum in MAXIMA.items()}
    record = dict(schema=REVISION, controller_plan_sha256=plan_sha256,
        mean_excess_depth_m=MEAN, maximum_excess_depth_by_event_m=MAXIMA,
        active_area_m2=area, n_active=count, shape=list(mask.shape), dx_m=dx, dy_m=dy,
        active_mask_sha256=hashlib.sha256(np.ascontiguousarray(mask).tobytes()).hexdigest(),
        previous_native_policy=asdict(base),
        effective_native_policy_by_event={k:asdict(v) for k,v in policies.items()},
        cold_checkpoint_carrier_event='water_1',
        selection='declared water event only; checkpoint carrier remains the water1 static recipe')
    return policies, record


def run_type(base, plan_sha, recheck):
    class NullPairRun(base):
        def __init__(self, *args, **kwargs):
            self.completion_revision = None
            super().__init__(*args, **kwargs)

        @property
        def completion(self):
            return self._completion_policies[getattr(self, '_completion_event', 'water_1')]

        @completion.setter
        def completion(self, value):
            self._completion_policies, self.completion_revision = build(value, self.mask,
                self.context.geometry, plan_sha256=plan_sha)

        def restart_identity_fields(self):
            return {**super().restart_identity_fields(),
                'null_comparison_completion':self.completion_revision,
                'null_comparison_controller_plan_sha256':plan_sha}

        def profile_record(self):
            return {**super().profile_record(), 'comparison_kind':'null_water_null_water',
                'null_comparison_completion':self.completion_revision,
                'null_comparison_controller_plan_sha256':plan_sha}

        def progress(self, **extra):
            return super().progress(comparison_kind='null_water_null_water',
                null_comparison_completion=self.completion_revision, **extra)

        def water(self, event_id, *args, **kwargs):
            recheck()
            if event_id not in EVENT_POLICY or hasattr(self, '_completion_event'):
                raise ValueError('unknown or overlapping water event')
            expected_cursor = {'wind_1':0, 'water_1':1, 'wind_2':2, 'water_2':3}[event_id]
            if self.next_event_index != expected_cursor:
                raise ValueError('water policy/event cursor mismatch')
            # Native zero-rain reconciliation belonging to either wind retains
            # the preceding 100um policy, as in the comparison experiment.
            self._completion_event = EVENT_POLICY[event_id]
            try:
                return super().water(event_id, *args, **kwargs)
            finally:
                del self._completion_event
    return NullPairRun
