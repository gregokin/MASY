"""Keep the locked native transport implementation and independently sealed controls."""
from pathlib import Path
import sys


def worker_main(argv, contract_path, contract_sha, plan_path, plan_sha, spec_path, spec_sha):
    import hashlib, types
    raw = Path(contract_path).read_bytes()
    if hashlib.sha256(raw).hexdigest() != contract_sha:
        raise ValueError('contract changed before cold worker')
    c = types.ModuleType('_null_pair_cold_contract'); c.__file__ = contract_path
    sys.modules[c.__name__] = c;exec(compile(raw,contract_path,'exec'),c.__dict__)
    plan = c.recheck(plan_path,plan_sha)
    spec = c.stage_spec(spec_path,spec_sha,plan)
    path, digest, entry, args_json, cache = argv
    c.need(path == str(c.LOCK) and digest == c.LOCK_SHA and entry == c.ENTRY
        and sys.pycache_prefix == cache, 'cold runtime entry/lock/cache differs')
    from masy import triplet_current_terrain_runtime as rt
    from masy import triplet_runtime as tr, triplet_lock as tl
    lock = rt.verify(path,expected_sha256=digest,current_refs=True)
    c.need(entry in lock['qualification']['entrypoints'], 'entrypoint is not qualified')
    tr.install_prefix(tl.import_prefix(lock))
    source,_ = rt.verify_imports(lock)
    from masy import paired_transport_balance_wtww_runner as native
    tr._check_import_sources(lock,sys.modules,rt._RUNTIME.refused_families,rt._RUNTIME.refused_detail)
    context = rt._context(path,digest,source,lock)
    actual_args = tl._json(args_json)
    c.need(actual_args == c.native_args(spec),'native arguments differ from sealed spec')
    budget_path = c.TASK.parent / 'recession_restart_20261218/controls/budget_base.py'
    budget = c.module(budget_path,plan['control_sources'][str(budget_path)],'_null_pair_accepted_budget')
    policy_path = c.CONTROL / 'completion_policy.py'
    policy = c.module(policy_path,plan['control_sources'][str(policy_path)],'_null_pair_completion')
    record = dict(schema='masy.shallow_null_pair.execution_budget.v1',
        plan=dict(path=plan_path,sha256=plan_sha), effective_event_wall_s=720000,
        original_max_event_calls=7200,effective_max_event_calls=72000,
        effective_movie_max_frames=2048,effective_movie_max_bytes=4 << 30,
        effective_water_journal_max_bytes=16 << 30,
        physical_update_laws_unchanged=True,native_completion_policy_unchanged=False,
        imported_prefix=[],event_ids=c.EVENTS)
    recheck = lambda:c.recheck(plan_path,plan_sha)
    cls = budget.budget_run_type(native.TransportBalanceWtwwRun,record,recheck)
    cls = policy.run_type(cls,plan_sha,recheck)
    result = native._main(actual_args,context,cls)
    context.recheck();recheck()
    c.need(result is None or type(result) is int,'unexpected native exit status')
    return 0 if result is None else result
