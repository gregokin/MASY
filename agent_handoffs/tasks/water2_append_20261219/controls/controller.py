"""One serial successor controller: wait, prove a native boundary, run water2.

Never signals/restarts/changes the predecessor or any other GPU. The only
transport it can dispatch is a single water2 process owned by its event guard.
The two bounded checkpoint-only children are genuinely waited and reaped here.
"""
from pathlib import Path
import argparse
import datetime
import fcntl
import hashlib
import json
import os
import resource
import shutil
import subprocess
import sys
import time

from contract import (TASK,CONTROL,OLD,UUID,OLD_LOCK,OLD_INPUT,OLD_PLAN,ENTRY,EVENTS,PREFIX,
    POLICY,ENVIRONMENT,MAXIMUM,MEAN,need,read,raw,sha,publish,module)


def utc():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def birth(pid):
    return dict(pid=pid,start_ticks=Path('/proc',str(pid),'stat').read_text().rsplit(')',1)[1].split()[19])


def state(stage,**extra):
    # A single replaceable heartbeat; every dispatch/proof/exit is exclusive.
    value = dict(stage=stage,utc=utc(),controller=birth(os.getpid()),predecessor_model_actions=0,
        other_gpu_actions=0,**extra)
    path = TASK/'controller_state_LOCAL_ONLY.json';temp = path.with_suffix('.staging')
    temp.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n');os.replace(temp,path)
    return value


def notification(kind,evidence,config):
    alert_path = TASK/(kind+'_alert_LOCAL_ONLY.json')
    if alert_path.exists():return
    ref = publish(alert_path,dict(kind=kind,utc=utc(),evidence=evidence,
        predecessor_model_actions=0,other_gpu_actions=0,physical_completion_claimed=False))
    command = [config['codex'],'queue','--resume','--thread',config['thread_id'],'--message',
        'Authorized appended 5 cm water2 controller: '+kind+'. Read '+str(alert_path)
        +' and '+str(TASK/'controller_state_LOCAL_ONLY.json')+'. Independently verify native/guard evidence, '
        'births, source/policy identities, physical budgets and genuine parent reaping. The prefix wind1-water1-wind2 '
        'must be counted once, with water1 at100um and appended water2 at200um maximum; mean unchanged. '
        'An alert alone is not physical completion or failure. Do not restart, signal, change controls or dispatch '
        'another model because of this alert. If physically complete, prepare requested outputs. Acknowledge locally.']
    with (TASK/(kind+'_notification_stdout_LOCAL_ONLY.log')).open('x') as out, (TASK/(kind+'_notification_stderr_LOCAL_ONLY.log')).open('x') as err:
        child = subprocess.Popen(command,stdout=out,stderr=err,stdin=subprocess.DEVNULL,
            env=config['notification_environment'])
        receipt = dict(command=command,pid=child.pid,reaped=False,alert=ref)
        timed_out = False
        try:
            receipt.update(birth(child.pid))
            try:code = child.wait(timeout=45)
            except subprocess.TimeoutExpired:
                timed_out = True;child.kill();code = child.wait()
        finally:
            if child.poll() is None:child.kill()
            code = child.wait()
    publish(TASK/(kind+'_notification_LOCAL_ONLY.json'),dict(receipt,reaped=True,exit_code=code,timed_out=timed_out))


def notice(kind,evidence,cfg):
    """Delivery/storage failures must never orphan the guard we actually own."""
    try:notification(kind,evidence,cfg)
    except Exception as exc:
        print(json.dumps(dict(notification_error=kind,detail=str(exc),utc=utc())),file=sys.stderr,flush=True)


def heartbeat(stage,**extra):
    try:state(stage,**extra)
    except OSError as exc:
        print(json.dumps(dict(heartbeat_storage_error=str(exc),utc=utc())),file=sys.stderr,flush=True)


def check_config(path,digest):
    cfg = read(path,digest)
    need(Path(path) == TASK/'controller_config_LOCAL_ONLY.json'
         and set(cfg) == {'schema','source_acceptance','lock','inputs','control_sources','codex','thread_id','max_watch_s','notification_environment'}
         and cfg['schema'] == 'masy.append_water2_controller.v1'
         and cfg['thread_id'] == '01a1cd67-0f97-7563-a20d-3c46c2168527'
         and cfg['max_watch_s'] == 504*3600,'closed authorized append controller config required')
    for name,digest in cfg['control_sources'].items():need(sha(name) == digest,'controller source changed: '+name)
    accepted = read(cfg['source_acceptance']['path'],cfg['source_acceptance']['sha256'])
    need(accepted['accepted'] is True and accepted['unresolved_blocking_findings'] == []
         and accepted['native_physical_qualification_complete'] is False,
         'source acceptance with explicit deferred real-boundary gates required')
    need(Path(cfg['codex']).is_file() and os.access(cfg['codex'],os.X_OK),'same-thread notification executable missing')
    # Preserve the user's real notification state; the cold model/controller
    # HOME remains run-owned. No tokens or general caller environment copied.
    need(cfg['notification_environment'] == dict(HOME='/home/okin',
        PATH='/home/okin/.local/bin:/usr/local/bin:/usr/bin:/bin',LC_ALL='C.UTF-8',
        XDG_RUNTIME_DIR='/run/user/1000'),'exact separate notification environment required')
    return cfg


def check_codec(cfg):
    lock = read(cfg['lock']['path'],cfg['lock']['sha256'])
    from masy import paired_restart as r
    expected = Path(lock['objects']['masy']['path'])/'source/src/masy/paired_restart.py'
    need(Path(r.__file__).resolve() == expected.resolve(),'controller codec is not the selected immutable source')
    return r


def idle(cfg):
    start = time.monotonic();healthy = 0
    while True:
        try:
            output = subprocess.check_output(['/usr/lib/wsl/lib/nvidia-smi',
                '--query-gpu=uuid,memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True,timeout=15)
            rows = [line.split(',') for line in output.splitlines() if line.split(',')[0].strip() == UUID]
            need(len(rows) == 1 and int(rows[0][1]) <= 1 and int(rows[0][2]) == 0,
                 'authorized GPU0 is not idle after genuine predecessor completion')
            need(shutil.disk_usage(TASK).free >= 24 << 30,'insufficient disk for bounded output/checkpoints/journal')
            healthy += 1
            if healthy == 2:return rows[0]
        except (OSError,ValueError,subprocess.SubprocessError) as exc:
            healthy = 0
            heartbeat('waiting_for_idle_gpu0',detail=str(exc))
            if time.monotonic()-start >= 600:
                notice('gpu0_idle_evidence_delayed',str(TASK/'controller_state_LOCAL_ONLY.json'),cfg)
        time.sleep(2 if healthy else 30)


def spec(stage,planref,checkpoint,transition=None,cold=None):
    return publish(TASK/(stage+'_spec_LOCAL_ONLY.json'),dict(schema='masy.append_water2_stage.v1',
        stage=stage,entrypoint=ENTRY,run_dir=str(TASK/(stage+'_01_LOCAL_ONLY')),
        plan=planref,restart_checkpoint=checkpoint,transition_proof=transition,cold_proof=cold))


def checkpoint_stage(stage,specref,cfg):
    run = TASK/(stage+'_01_LOCAL_ONLY');run.mkdir()
    command = ['/home/okin/MAPLE/.venv/bin/python','-B',str(CONTROL/'launch_case.py'),
        '--entrypoint',ENTRY,'--stage',stage,'--spec',specref['path'],'--spec-sha256',specref['sha256'],
        '--run-dir',str(run)]
    def limits():
        resource.setrlimit(resource.RLIMIT_CPU,(1200,1210));resource.setrlimit(resource.RLIMIT_CORE,(0,0))
    start = time.monotonic();timed_out = False
    with (run/'stdout_LOCAL_ONLY.log').open('x') as out,(run/'stderr_LOCAL_ONLY.log').open('x') as err:
        child = subprocess.Popen(command,cwd=TASK,env=ENVIRONMENT,stdout=out,stderr=err,
            stdin=subprocess.DEVNULL,start_new_session=True,preexec_fn=limits)
        record = dict(command=command,pid=child.pid,reaped=False,stage=stage,
            physical_events_authorized=False,utc_start=utc(),wall_limit_s=1200)
        launch = run/'launch_LOCAL_ONLY.json'
        try:
            record.update(birth(child.pid))
            try:launch.write_text(json.dumps(record,indent=2)+'\n')
            except OSError as exc:record['initial_receipt_storage_error']=str(exc)
            while child.poll() is None and time.monotonic()-start <= 1200:
                heartbeat(stage+'_running',child=record);time.sleep(10)
        finally:
            # This is exclusively a bounded checkpoint-only child, never the
            # transport guard/model. Reap it even on receipt/heartbeat errors.
            if child.poll() is None:
                timed_out = time.monotonic()-start > 1200
                child.terminate()
                try:code = child.wait(timeout=15)
                except subprocess.TimeoutExpired:child.kill();code = child.wait()
            else:code = child.wait()
    record.update(exit_code=code,reaped=True,timed_out=timed_out,wall_s=time.monotonic()-start,utc_end=utc())
    launch.write_text(json.dumps(record,indent=2)+'\n')
    need(code == 0 and not timed_out,stage+' native checkpoint-only child did not finish successfully')
    # This independent CPU process never advances a model or creates a GPU context.
    lock = read(cfg['lock']['path'],cfg['lock']['sha256'])
    prefix = [str(CONTROL),*lock['sys_path_prefix']]
    code = 'import sys,json,runpy;sys.path[:0]=json.loads(sys.argv[1]);p=sys.argv[2];sys.argv=sys.argv[2:];runpy.run_path(p,run_name="__main__")'
    command = ['/home/okin/MAPLE/.venv-cupy/bin/python','-I','-B','-c',code,json.dumps(prefix),
        str(CONTROL/'verify_cold.py'),'--spec',specref['path'],'--spec-sha256',specref['sha256']]
    cache = run/'verification_cache_LOCAL_ONLY'
    for name in ('numba','matplotlib'):(cache/name).mkdir(parents=True,exist_ok=False)
    verification_env = {**ENVIRONMENT,'NUMBA_CACHE_DIR':str(cache/'numba'),
        'MPLCONFIGDIR':str(cache/'matplotlib')}
    with (run/'verification_stdout_LOCAL_ONLY.log').open('x') as out,(run/'verification_stderr_LOCAL_ONLY.log').open('x') as err:
        verifier = subprocess.Popen(command,stdout=out,stderr=err,env=verification_env,stdin=subprocess.DEVNULL)
        record = dict(command=command,pid=verifier.pid)
        try:
            record.update(birth(verifier.pid))
            try:status = verifier.wait(timeout=300)
            except subprocess.TimeoutExpired:
                verifier.kill();verifier.wait();raise ValueError('independent cold verifier exceeded its bound')
        finally:
            if verifier.poll() is None:verifier.kill()
            verifier.wait()
    publish(run/'verification_exit_LOCAL_ONLY.json',dict(record,reaped=True,exit_code=status))
    need(status == 0,'independent native payload/accounting verification failed')
    path = TASK/(stage+'_verification_LOCAL_ONLY.json')
    proof = read(path)
    need(proof['verified'] is True,'native cold verification did not pass')
    return dict(path=str(path),sha256=sha(path)),proof['new_checkpoint']


def dispatch(cfg,planref,checkpoint,transition,cold,owned_guards):
    specref = spec('run',planref,checkpoint,transition,cold)
    acceptance = publish(TASK/'dispatch_acceptance_LOCAL_ONLY.json',dict(accepted=True,
        native_transition_verified=True,ordinary_cold_restore_verified=True,
        unresolved_blocking_findings=[],checkpoint=checkpoint,source_acceptance=cfg['source_acceptance'],
        prefix_event_ids=PREFIX,remaining_event_ids=['water_2'],physical_completion_claimed=False))
    pins = {**cfg['control_sources']}
    for path in [Path(planref['path']),Path(specref['path']),Path(acceptance['path']),
            Path(transition['path']),Path(cold['path']),TASK/'predecessor_verification_LOCAL_ONLY.json',
            Path(cfg['source_acceptance']['path']),Path(cfg['lock']['path']),
            Path(cfg['inputs']['path'])/'input_manifest.json']:
        pins[str(path)] = sha(path)
    command = ['/home/okin/MAPLE/.venv/bin/python','-B',str(CONTROL/'launch_case.py'),
        '--entrypoint',ENTRY,'--stage','run','--spec',specref['path'],'--spec-sha256',specref['sha256'],'--run-dir','{run}']
    doc = dict(schema='masy.per_event_supervision.config.v1',mode='spawn',run_dir=str(TASK/'run_01_LOCAL_ONLY'),
        event_ids=['water_2'],gpu_uuid=UUID,**POLICY,expected_sha256=pins,expected_model_entry=ENTRY,
        state_path=str(TASK/'guard_state_LOCAL_ONLY.json'),exit_path=str(TASK/'guard_exit_LOCAL_ONLY.json'),
        command=command,environment=ENVIRONMENT)
    guardref = publish(TASK/'guard_config_LOCAL_ONLY.json',doc)
    idle(cfg)
    command = ['/home/okin/MAPLE/.venv/bin/python','-B',str(CONTROL/'spawn_guard.py'),
        '--config',guardref['path'],'--config-sha256',guardref['sha256']]
    with (TASK/'guard_stdout_LOCAL_ONLY.log').open('x') as out,(TASK/'guard_stderr_LOCAL_ONLY.log').open('x') as err:
        guard = subprocess.Popen(command,cwd=TASK,env=os.environ.copy(),stdout=out,stderr=err,
            stdin=subprocess.DEVNULL,start_new_session=True)
        # Register actual ownership before any fallible metadata/receipt call.
        owned_guards.append(guard)
        identity = birth(guard.pid)
    publish(TASK/'guard_launch_LOCAL_ONLY.json',dict(command=command,**identity,guard_config=guardref,
        original_parent_is_controller=True,physical_completion_claimed=False,utc=utc()))
    return guard,identity,guardref


def monitor(guard,identity,guardref,cfg):
    start = time.monotonic();bad_since = None
    # The guard owns active-event budgets and indefinite preserved holds.
    # This parent retains its actual Popen until a genuine wait, including
    # telemetry pauses, long holds and temporary evidence/storage failures.
    while True:
        try:
            failure = TASK/'run_01_LOCAL_ONLY/model/failure.json'
            gpath = TASK/'guard_state_LOCAL_ONLY.json'
            g = read(gpath) if gpath.exists() else None
            if g is not None:
                need(g['supervisor']['pid'] == identity['pid'] and g['supervisor']['start_ticks'] == identity['start_ticks'],
                     'successor guard identity changed')
                if failure.exists():notice('native_failure',str(failure),cfg)
                elif g.get('violations') or g.get('errors') or g.get('hold_error') or (g.get('pause') and not g['pause'].get('auto_resume')):
                    notice('guard_hold',str(gpath),cfg)
            bad_since = None
        except (OSError,ValueError,KeyError,TypeError) as exc:
            bad_since = time.monotonic() if bad_since is None else bad_since
            heartbeat('monitor_evidence_temporarily_unavailable',detail=str(exc),guard=identity)
            if time.monotonic()-bad_since >= 300:
                notice('monitoring_evidence_error',str(TASK/'controller_state_LOCAL_ONLY.json'),cfg)
        code = guard.poll()
        if code is not None:
            code = guard.wait()
            try:
                publish(TASK/'guard_parent_wait_LOCAL_ONLY.json',dict(**identity,exit_code=code,reaped=True,
                    method='controller_original_popen_wait',utc=utc()))
            except OSError as exc:
                heartbeat('guard_reaped_receipt_storage_error',detail=str(exc),guard=identity,exit_code=code)
                notice('monitoring_storage_error','genuine wait succeeded; receipt publication failed: '+str(exc),cfg)
            final = TASK/'guard_exit_LOCAL_ONLY.json'
            if code == 0 and final.exists() and (TASK/'run_01_LOCAL_ONLY/model/result.json').exists():
                heartbeat('completion_evidence',guard=identity,guard_config=guardref)
                notice('completion_evidence',str(final),cfg)
            else:
                heartbeat('guard_exited',guard=identity,exit_code=code)
                notice('guard_exited',str(final),cfg)
            return
        if time.monotonic()-start >= 216*3600:
            notice('long_guard_watch','guard remains original Popen child; preserved holds exclude active event time',cfg)
        heartbeat('water2_guard_running',guard=identity,guard_config=guardref)
        time.sleep(30)


def main():
    ap = argparse.ArgumentParser(allow_abbrev=False)
    ap.add_argument('--config',required=True);ap.add_argument('--config-sha256',required=True)
    args = ap.parse_args();cfg = check_config(args.config,args.config_sha256)
    check_codec(cfg)
    # Singleton lives for this controller's whole lifetime; a restart does not
    # inherit authorization to repeat already published dispatches.
    lockfile = (TASK/'controller.lock_LOCAL_ONLY').open('a+')
    fcntl.flock(lockfile,fcntl.LOCK_EX|fcntl.LOCK_NB)
    need(not (TASK/'controller_launch_consumed_LOCAL_ONLY.json').exists(),'controller launch already consumed; refuse replay')
    publish(TASK/'controller_launch_consumed_LOCAL_ONLY.json',dict(controller=birth(os.getpid()),utc=utc()))
    ppath = CONTROL/'predecessor.py'
    p = module(ppath,cfg['control_sources'][str(ppath)],'_append_waiting_predecessor')
    start = time.monotonic();bad_since = None;exiting_since = None;owned_guards = []
    try:
        while True:
            # Reauthenticate accepted sources before any possible next action.
            check_config(args.config,args.config_sha256)
            try:
                status,facts = p.observe()
                bad_since = None
            except (OSError,ValueError,KeyError,TypeError) as exc:
                bad_since = time.monotonic() if bad_since is None else bad_since
                heartbeat('predecessor_evidence_temporarily_unavailable',detail=str(exc))
                if time.monotonic()-bad_since >= 300:
                    notice('predecessor_monitoring_error',str(TASK/'controller_state_LOCAL_ONLY.json'),cfg)
                time.sleep(30);continue
            heartbeat('waiting_for_predecessor' if status == 'running' else status,predecessor=facts)
            if status == 'complete_verified':break
            if status in ('native_failure','completion_refused'):
                notice('predecessor_'+status,str(OLD/'guard_state_LOCAL_ONLY.json'),cfg);return 2
            if status == 'guard_hold':
                notice('predecessor_guard_hold',str(OLD/'guard_state_LOCAL_ONLY.json'),cfg)
            if status == 'exiting':
                exiting_since = time.monotonic() if exiting_since is None else exiting_since
                if time.monotonic()-exiting_since >= 300:
                    notice('predecessor_reaping_delayed',str(OLD/'guard_exit_LOCAL_ONLY.json'),cfg)
            else:exiting_since = None
            need(status in ('running','exiting','recoverable_pause','guard_hold'),'unknown predecessor observation')
            if time.monotonic()-start >= cfg['max_watch_s']:
                notice('long_predecessor_watch','continuing read-only; original per-event guard remains sole owner',cfg)
            time.sleep(30)
        predecessor = p.verify_complete();idle(cfg)
        pref = publish(TASK/'predecessor_verification_LOCAL_ONLY.json',predecessor)
        # Decode the exact native envelope using the new codec, rather than
        # rounding any float/fraction or re-reading diagnostic arrays.
        # The detached controller is cold-launched with this exact immutable
        # prefix; assert its actual codec origin again at the terminal gate.
        r = check_codec(cfg)
        envelope,_,_ = r.read_restart(predecessor['checkpoint']['path'],predecessor['checkpoint']['sha256'])
        prefix_revision = envelope['identity']['completion_policy_revision']
        need(prefix_revision['controller_plan_sha256'] == OLD_PLAN,'original water1 completion policy lost')
        append = dict(schema='masy.append_after_terminal_wind2.v1',
            parent_checkpoint=predecessor['checkpoint'],parent_source_lock_sha256=OLD_LOCK,
            parent_input_manifest_sha256=OLD_INPUT,prefix_event_ids=PREFIX,appended_event_ids=['water_2'],
            parent_sequence_sha256=envelope['identity']['sequence_sha256'],
            prefix_completion_revision_sha256=r.digest(r.canonical(prefix_revision)))
        parent_inputs = dict(path=str(TASK.parent/'wind_erosion_water_loss_20261210/full_inputs_01_LOCAL_ONLY'),sha256=OLD_INPUT)
        plan = dict(schema='masy.append_water2_plan.v1',parent_lock=dict(path=str(OLD/'runtime_02_LOCAL_ONLY/triplet_lock.json'),sha256=OLD_LOCK),
            lock=cfg['lock'],parent_inputs=parent_inputs,inputs=cfg['inputs'],gpu_uuid=UUID,
            parent_checkpoint=predecessor['checkpoint'],parent_time_s_hex=predecessor['final_native_time_s_hex'],
            prefix_event_ids=PREFIX,remaining_event_ids=['water_2'],water_duration_s=600.,water_intensity_mm_h=1080.,
            max_excess_depth_m=MAXIMUM,mean_excess_depth_m=MEAN,max_event_calls=72000,resource_policy=POLICY,
            predecessor_verification=pref,control_sources=cfg['control_sources'],
            prefix_completion_revision=prefix_revision,append_schedule_revision=append)
        planref = publish(TASK/'controller_plan_LOCAL_ONLY.json',plan)
        migration = spec('migration',planref,predecessor['checkpoint'])
        transition,checkpoint = checkpoint_stage('migration',migration,cfg)
        preflight = spec('preflight',planref,checkpoint,transition)
        cold,_ = checkpoint_stage('preflight',preflight,cfg)
        check_config(args.config,args.config_sha256);p.verify_complete();idle(cfg)
        guard,identity,guardref = dispatch(cfg,planref,checkpoint,transition,cold,owned_guards)
        state('water2_guard_dispatched',guard=identity,guard_config=guardref)
        notice('water2_dispatched',str(TASK/'guard_launch_LOCAL_ONLY.json'),cfg)
        monitor(guard,identity,guardref,cfg)
        return 0
    except Exception as exc:
        reason = 'controller_dispatch_error_owner_retained' if owned_guards else 'controller_stopped'
        heartbeat(reason,exception_type=type(exc).__name__,detail=str(exc))
        notice(reason,str(TASK/'controller_state_LOCAL_ONLY.json'),cfg)
        raise
    finally:
        # Even a receipt/metadata error after Popen cannot discard ownership.
        for guard in owned_guards:
            if not (TASK/'guard_parent_wait_LOCAL_ONLY.json').exists():
                refpath = TASK/'guard_config_LOCAL_ONLY.json'
                ref = dict(path=str(refpath),sha256='unavailable_after_dispatch_error')
                try:ref['sha256'] = sha(refpath)
                except (OSError,ValueError):pass
                try:identity = birth(guard.pid)
                except (OSError,ValueError,IndexError):identity = dict(pid=guard.pid,start_ticks='unavailable_after_dispatch_error')
                monitor(guard,identity,ref,cfg)


if __name__ == '__main__':
    raise SystemExit(main())
