"""Run-scoped native completion parameters; no water or sediment update law."""
from dataclasses import asdict, replace
import hashlib
import math

REVISION = "masy.excess_mean_completion_100um.v1"
MAX_DEPTH_M = 1e-4
MEAN_DEPTH_M = 1e-4 / 300.0


def build(base, mask, geometry, *, plan_sha256):
    import numpy as np
    from maple_syrup.pond_event import PondCompletionPolicy
    if type(base) is not PondCompletionPolicy:
        raise TypeError("actual native PondCompletionPolicy required")
    base.validated()
    if base.max_depth_m != 1e-8 or base.surface_volume_m3 != 1e-6:
        raise ValueError("only the original excess-water policy can receive this revision")
    if (type(mask) is not np.ndarray or mask.dtype != np.bool_ or mask.ndim != 2
            or mask.shape != (geometry.ny, geometry.nx)):
        raise ValueError("the validated native host footprint is required")
    dx, dy = float(geometry.dx_m), float(geometry.dy_m)
    if not (math.isfinite(dx) and dx > 0 and dx == dy):
        raise ValueError("native pond diagnostics require finite square cells")
    count = int(np.count_nonzero(mask))
    area = count * dx * dy
    if count <= 0 or not math.isfinite(area) or area <= 0:
        raise ValueError("nonempty finite active footprint required")
    if (type(plan_sha256) is not str or len(plan_sha256) != 64
            or any(x not in "0123456789abcdef" for x in plan_sha256)):
        raise ValueError("external controller-plan SHA256 required")
    policy = replace(base, max_depth_m=MAX_DEPTH_M,
                     surface_volume_m3=MEAN_DEPTH_M * area).validated()
    record = dict(schema=REVISION, controller_plan_sha256=plan_sha256,
        mode="domain_average", max_excess_depth_m=MAX_DEPTH_M,
        mean_excess_depth_m=MEAN_DEPTH_M, reference_area_m2=300.0,
        reference_original_volume_m3=1e-6, mean_reference_relaxation_factor=100,
        max_depth_relaxation_factor=10000, n_active=count,
        shape=list(mask.shape), dx_m=dx, dy_m=dy, active_area_m2=area,
        active_mask_sha256=hashlib.sha256(np.ascontiguousarray(mask).tobytes()).hexdigest(),
        previous_native_policy=asdict(base), effective_native_policy=asdict(policy))
    return policy, record


def apply(run, plan_sha256):
    """Build from the actual validated mask; this function never mutates a state."""
    policy, record = build(run._native_completion, run.mask,
                           run.context.geometry, plan_sha256=plan_sha256)
    run._native_completion = policy
    run.completion_revision = record
    return record


def check_topology(run):
    import numpy as np
    mask = np.asarray(run.original_topology.active)
    if (not np.array_equal(mask, run.mask)
            or float(run.original_topology.dx_m) != float(run.context.geometry.dx_m)):
        raise ValueError("completion area differs from the genuine native topology")
