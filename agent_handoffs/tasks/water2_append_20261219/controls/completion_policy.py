"""Only the approved water2 stopping-parameter change; no physical update law."""
from pathlib import Path
from dataclasses import asdict, replace
import hashlib
import sys
import types

TASK = Path(__file__).resolve().parent.parent
LEGACY = TASK.parent / 'recession_restart_20261218/controls/completion_policy.py'
LEGACY_SHA = '2b97c7e96772d796a725650d9adf870fd0359342259b64b326652e7436114259'
LEGACY_PLAN_SHA = '7de84852e2a98aa652c6b4a6ab342c64f795ae1b57745012ccc9b6f08ea54d78'
MAX_DEPTH_M = 2e-4
MEAN_DEPTH_M = 1e-4 / 300


def legacy_module():
    raw = LEGACY.read_bytes()
    if LEGACY.is_symlink() or hashlib.sha256(raw).hexdigest() != LEGACY_SHA:
        raise ValueError('original accepted 100 um parameter source changed')
    module = types.ModuleType('_append_original_100um_policy')
    module.__file__ = str(LEGACY)
    sys.modules[module.__name__] = module
    exec(compile(raw,str(LEGACY),'exec'),module.__dict__)
    return module


def build(base, mask, geometry, *, prefix_revision, plan_sha256):
    """Accept the native constructor baseline OR exact restored 100 um policy.

    Both routes derive the same 200 um policy and identical new identity. The
    complete old revision must reproduce from the actual geometry/mask before
    it can be retained as the preceding events' policy provenance.
    """
    from maple_syrup.pond_event import PondCompletionPolicy
    from masy.paired_restart import canonical, digest
    if type(base) is not PondCompletionPolicy:
        raise TypeError('actual native PondCompletionPolicy required')
    base.validated()
    if (type(prefix_revision) is not dict or type(plan_sha256) is not str
            or len(plan_sha256) != 64 or any(x not in '0123456789abcdef' for x in plan_sha256)):
        raise ValueError('bound old policy and new controller plan required')
    base_fields = asdict(base)
    if base_fields not in (prefix_revision.get('previous_native_policy'),
                           prefix_revision.get('effective_native_policy')):
        raise ValueError('native completion fields differ beyond the accepted original/100 um policies')
    original = replace(base, max_depth_m=1e-8, surface_volume_m3=1e-6).validated()
    old_policy, old_revision = legacy_module().build(original, mask, geometry,
                                                    plan_sha256=LEGACY_PLAN_SHA)
    if canonical(old_revision) != canonical(prefix_revision):
        raise ValueError('old completion identity does not reproduce from actual native geometry and mask')
    new = replace(old_policy,max_depth_m=MAX_DEPTH_M).validated()
    record = dict(schema='masy.appended_water2_completion.v1',controller_plan_sha256=plan_sha256,
        applied_event_ids=['water_2'],max_excess_depth_m=MAX_DEPTH_M,
        mean_excess_depth_m=MEAN_DEPTH_M,mode='domain_average',
        prefix_completion_revision=old_revision,prefix_completion_revision_sha256=digest(canonical(old_revision)),
        active_area_m2=old_revision['active_area_m2'],n_active=old_revision['n_active'],
        shape=old_revision['shape'],active_mask_sha256=old_revision['active_mask_sha256'],
        previous_native_policy=asdict(old_policy),effective_native_policy=asdict(new))
    return new,record


def check_topology(run):
    return legacy_module().check_topology(run)
