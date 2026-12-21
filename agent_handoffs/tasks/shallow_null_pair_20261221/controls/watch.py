"""Read-only same-thread notification using the accepted bounded observer loop."""
from pathlib import Path
import re
import sys
import types
from contract import TASK,CONTROL,UUID,LOCK_SHA,EVENTS,POLICY,read,sha,need,module

BASE=TASK.parent/'telemetry_recovery_20261208/observer/watch.py'
BASE_SHA='52fd749362fc3ecc04fa90155e2276965d5b18400d3033b1fac394b8aff34535'
need(sha(BASE)==BASE_SHA,'observer source differs')
raw=BASE.read_bytes();old=b'time.monotonic() - start > 168 * 3600'
need(raw.count(old)==1,'observer expiry source differs')
raw=raw.replace(old,b'time.monotonic() - start > 1000 * 3600')
v=types.ModuleType('_shallow_null_readonly_watch');v.__file__=str(BASE)
sys.modules[v.__name__]=v;exec(compile(raw,str(BASE),'exec'),v.__dict__)
v.LIMITS=dict(POLICY)
OUTPUT=TASK/'observer_LOCAL_ONLY'
RUN=TASK/'run_01_LOCAL_ONLY'
PROFILE='masy.paired_transport_balance_wtww_runner.cuda.v1'


def validate(config):
    keys={'schema','case_id','task_dir','run_dir','guard_state','guard_exit','guard','model',
        'guard_config_sha256','gpu_uuid','lock_sha256','inputs_sha256','profile','event_ids','thread_id','codex'}
    need(type(config) is dict and set(config)==keys,'closed watch configuration required')
    expected=dict(schema='masy.shallow_null_pair.watch.v1',case_id='shallow_5cm_null1080',
        task_dir=str(OUTPUT),run_dir=str(RUN),guard_state=str(TASK/'guard_state_LOCAL_ONLY.json'),
        guard_exit=str(TASK/'guard_exit_LOCAL_ONLY.json'),gpu_uuid=UUID,lock_sha256=LOCK_SHA,
        profile=PROFILE,event_ids=EVENTS,thread_id=v.THREAD)
    need(all(config.get(k)==value for k,value in expected.items()),'watch scope differs')
    guard=read(TASK/'guard_config_LOCAL_ONLY.json',config['guard_config_sha256'])
    pins=guard['expected_sha256']
    need(pins.get(str(Path(__file__).resolve()))==sha(Path(__file__).resolve()),'watch source changed')
    spec=read(TASK/'production_spec_LOCAL_ONLY.json',pins[str(TASK/'production_spec_LOCAL_ONLY.json')])
    need(spec['inputs']['sha256']==config['inputs_sha256'],'watch input identity differs')
    for key in ('guard','model'):
        birth=config[key]
        need(type(birth) is dict and set(birth)=={'pid','start_ticks'} and type(birth['pid']) is int
            and birth['pid']>1 and type(birth['start_ticks']) is str
            and re.fullmatch(r'[0-9]+',birth['start_ticks']) is not None,'invalid exact watch birth')
    need(config['guard']['pid']!=config['model']['pid'],'guard/model births must differ')
    need(Path(config['codex']).is_file() and config['codex']==
        '/home/okin/.codex/packages/standalone/releases/0.170.0-x86_64-unknown-linux-musl/bin/codex','notification executable differs')
    v._own_directory(OUTPUT)
    need(not any((OUTPUT/name).exists() for name in v.OUTPUTS),'existing watch evidence; no duplicate observer')


def terminal(config,*,recheck_missing=True):
    failure=v.read_json(RUN/'model/failure.json')
    if failure is not None:
        return 'native_failure',dict(evidence=str(RUN/'model/failure.json'),
            error_type=failure.get('error_type'),error_detail=failure.get('error_detail'))
    guard=v.read_json(config['guard_state']);exited=v.read_json(config['guard_exit'])
    if guard is not None and not(v.guard_matches(guard,config) and v.policy_matches(guard,config)):
        return 'guard_identity_or_policy_mismatch',dict(evidence=config['guard_state'])
    recovering=guard is not None and v.recoverable_pause(guard)
    if guard is not None and not recovering and (guard.get('pause') is not None
        or guard.get('violations') or guard.get('errors') or guard.get('hold_error')):
        return 'guard_hold',dict(evidence=config['guard_state'],pause=guard.get('pause'))
    if exited is not None:
        result=v._object(v.read_json(RUN/'model/result.json'))
        r=v._object(exited.get('reaping'));owner=v.read_json(TASK/'guard_parent_wait_LOCAL_ONLY.json')
        good=(v.guard_matches(exited,config) and v.policy_matches(exited,config)
            and exited.get('success') is True and exited.get('sources_unchanged_at_exit') is True
            and r.get('verified') is True and r.get('method')=='supervisor_popen_wait'
            and type(r.get('exit_code')) is int and r['exit_code']==0
            and r.get('model_process_absent_after') is True and exited.get('model_exit_code')==0
            and not exited.get('violations') and not exited.get('errors') and not exited.get('hold_error')
            and exited.get('pause') is None
            and v._object(exited.get('event_clock')).get('accepted_prefix')==EVENTS)
        native=(result.get('complete') is True and result.get('physical_complete') is True
            and result.get('movie_history_complete') is True and result.get('profile')==PROFILE
            and [row.get('event_id') for row in result.get('accepted_events',[])]==EVENTS
            and result.get('input_manifest_sha256')==config['inputs_sha256']
            and v._object(result.get('source_lock')).get('lock_sha256')==LOCK_SHA
            and v._object(result.get('null_comparison_completion')).get('maximum_excess_depth_by_event_m')
                =={'water_1':1e-4,'water_2':2e-4})
        if good and native:
            if v.process_state(config['model']) is not None or v.process_state(config['guard']) is not None:
                return None,None
            if owner is None:return None,None
            if owner.get('guard')==config['guard'] and owner.get('reaped') is True and owner.get('exit_code')==0:
                return 'completion_evidence',dict(guard_exit=config['guard_exit'],
                    native_result=str(RUN/'model/result.json'),guard_parent_wait=str(TASK/'guard_parent_wait_LOCAL_ONLY.json'))
        return 'terminal_evidence_needs_diagnosis',dict(evidence=config['guard_exit'])
    if v.process_state(config['guard']) in (None,'Z','X'):
        if recheck_missing:return terminal(config,recheck_missing=False)
        return 'supervisor_missing',dict(evidence=config['guard_state'])
    if guard is None:raise ValueError('bound live guard has no state')
    return None,None


def callback(config,kind,alert,storage_error=None):
    message=('Authorized matched 5cm null-water-null-water GPU0 watch: '+kind+'. Read '+str(alert)+
        '. Independently verify actual native/guard evidence, births, locked sources, 100um water1/200um water2 '
        'policies, physical budgets and genuine model/guard Popen reaping. An alert alone is not physical completion '
        'or model failure. Acknowledge locally. ')
    if kind=='completion_evidence':
        message+=('After full verification, compare water sediment export against the completed 5cm wind case '
            '(6.667312609424658kg), count each event once, retain source qualifications and prepare analogous movies. ')
    else:message+='Diagnose and report the concrete native, guard or monitoring cause. '
    message+='Do not restart, signal, change controls or dispatch another model.'
    if storage_error:message+=' Watch storage error: '+storage_error[:200]
    return message


v.SCHEMA='masy.shallow_null_pair.watch.v1'
v.validate_config=validate;v.terminal=terminal;v.callback_message=callback
v._pause_duration=lambda pause:0.

if __name__=='__main__':raise SystemExit(v.main())
