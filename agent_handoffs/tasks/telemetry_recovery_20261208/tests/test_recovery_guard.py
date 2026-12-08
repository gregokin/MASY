"""CPU-only recovery qualification: private dummy processes and synthetic JSON.

No model, CUDA, nvidia-smi, production PID or saved simulation payload is used.
Only birth-authenticated processes created by these fixtures may be signalled.
"""
from pathlib import Path
import copy
import hashlib
import importlib.util
import json
import os
import signal
import subprocess
import sys
import tempfile
import threading
import time
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

CONTROL = Path(__file__).resolve().parents[1] / "control/recovery_guard.py"
SPEC = importlib.util.spec_from_file_location("recovery_guard_cpu_tests", CONTROL)
r = importlib.util.module_from_spec(SPEC); SPEC.loader.exec_module(r)
s = r.s
UUID = "FIXTURE-TELEMETRY-RECOVERY-CPU-ONLY"
ENTRY = "fixture.telemetry_recovery_dummy:main"

DUMMY = r'''
import argparse,json,os,time
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--entry');p.add_argument('--run-dir');p.add_argument('--events',type=int);a=p.parse_args()
root=Path(a.run_dir);model=root/'model';history=model/'surface_history_LOCAL_ONLY';history.mkdir(parents=True)
events=['wind_1','water_1','wind_2','water_2'][:a.events];accepted=[];count=0
def publish():
 tmp=model/'progress.json.tmp';tmp.write_text(json.dumps(dict(accepted_events=[dict(event_id=x) for x in accepted],
  counters=dict(evolve_calls=count),stage='CPU_FIXTURE_ONLY',active_event=events[-1])));os.replace(tmp,model/'progress.json')
def boundary(event):
 name='CPU_FIXTURE_'+event+'.frame';(history/name).write_text('CPU FIXTURE ONLY; NOT AN ARRAY\n')
 with (history/'index.jsonl').open('a') as out:out.write(json.dumps(dict(file=name,metadata=dict(phase='boundary',event_id=event)))+'\n')
for event in events[:-1]:boundary(event);accepted.append(event);publish();time.sleep(.005)
while not (root/'finish_fixture').exists():count+=1;publish();time.sleep(.02)
boundary(events[-1]);accepted.append(events[-1]);publish()
(model/'result.json').write_text(json.dumps(dict(complete=True,physical_complete=True,movie_history_complete=True,fixture=True)))
'''

PARENT = r'''
import hashlib,importlib.util,json,sys
from pathlib import Path
base,config_path=sys.argv[1:];spec=importlib.util.spec_from_file_location('fixture_original_vendor',base)
s=importlib.util.module_from_spec(spec);spec.loader.exec_module(s)
raw=Path(config_path).read_bytes();doc=json.loads(raw);s.EVENT_IDS=tuple(doc['event_ids'])
fx=s.FixtureOverrides(event_wall_s=30,aggregate_cpu_soft_s=120,aggregate_cpu_hard_s=130,cpu_margin_s=2,
 interpreters=(sys.executable,),poll_s=.03,gpu_interval_s=.03,source_interval_s=.05,exit_wait_s=3)
c=s.build_config(doc,'spawn',fixture=fx,config_path=config_path,config_sha256=hashlib.sha256(raw).hexdigest())
def probe(uuid):
 try:
  progress=json.loads((Path(c.run_dir)/'model/progress.json').read_bytes())
  if progress['counters']['evolve_calls']>=3:raise OSError('fixture telemetry outage')
 except (FileNotFoundError,ValueError,KeyError):pass
 return s.GpuReading(uuid,0,0,'CPU FIXTURE ONLY')
raise SystemExit(s.Supervisor(c,gpu_probe=probe,install_signal_handlers=True).run())
'''

HOLDER = r'''
"""Private CPU holder fixture: the original guard remains the true parent."""
import copy,hashlib,importlib.util,json,os,signal,sys,time
from pathlib import Path
control,config_path=sys.argv[1:];spec=importlib.util.spec_from_file_location('fixture_holder_control',control)
r=importlib.util.module_from_spec(spec);spec.loader.exec_module(r);s=r.s
raw=Path(config_path).read_bytes();cfg=json.loads(raw);prior=json.loads(Path(cfg['prior_state']).read_bytes())
run=Path(cfg['run_dir']);model=prior['model']['pid'];parent=prior['supervisor']['pid']
os.kill(parent,signal.SIGSTOP)
while s.read_proc_stat(parent).state!='T':time.sleep(.01)
clock=r.CarriedClock(tuple(prior['event_clock']['event_ids']),30,s.epoch_from_iso(json.loads((run/'launch.json').read_bytes())['utc_start']))
metadata=s.RunMetadata(str(run),clock.event_ids);ids,mtimes,_=metadata.poll();wall,mono=time.time(),time.monotonic()
clock.observe(ids,mtimes,wall,mono);r.restore_clock(clock,prior['event_clock'],wall,mono)
clock.resume(time.time(),time.monotonic());os.killpg(model,signal.SIGCONT);time.sleep(.12)
os.killpg(model,signal.SIGSTOP)
while s.read_proc_stat(model).state!='T':time.sleep(.01)
clock.pause(time.time(),time.monotonic(),'device_monitor_unavailable')
state=copy.deepcopy(prior);birth=s.read_proc_stat(os.getpid()).start_ticks
state['supervisor'].update(pid=os.getpid(),start_ticks=birth,config_sha256=hashlib.sha256(raw).hexdigest())
state['pause']=dict(reason='device_monitor_unavailable',utc=s.utc_now(),additional_reasons=[],stop_confirmed=True,auto_resume=False)
while s.read_proc_stat(model) is not None and s.read_proc_stat(model).state=='T':
 state['event_clock']=clock.snapshot(time.time(),time.monotonic())
 tmp=Path(cfg['state_path']+'.tmp');tmp.write_text(json.dumps(state));os.replace(tmp,cfg['state_path']);time.sleep(.02)
# The new guard may release this superseded holder ONLY after the model exited.
current=s.read_proc_stat(model)
Path(cfg['retirement_path']).write_text(json.dumps(dict(model_state=None if current is None else current.state,
 model_pid=model,real_reaper_pid=parent,holder_pid=os.getpid(),holder_start_ticks=birth)))
'''


def wait_for(fn, label, seconds=8):
    until = time.monotonic() + seconds
    while time.monotonic() < until:
        value = fn()
        if value: return value
        time.sleep(.025)
    raise AssertionError("timed out: " + label)


def read_json(path):
    try: return json.loads(Path(path).read_bytes())
    except (FileNotFoundError, ValueError): return None


def healthy(uuid):
    return s.GpuReading(uuid, 0, 0, "CPU FIXTURE ONLY")


class ActualOwnedCpuTests(unittest.TestCase):
    def actual_handoff(self, event_count, chain):
        original_events = s.EVENT_IDS
        s.EVENT_IDS = tuple(original_events[:event_count])
        try:
            with tempfile.TemporaryDirectory(prefix="telemetry_recovery_cpu_fixture_") as temp:
                root=Path(temp).resolve();ctl=root/'control';ctl.mkdir(mode=0o700);run=root/'run'
                model_py=root/'dummy.py';parent_py=root/'parent.py';holder_py=root/'holder.py'
                model_py.write_text(DUMMY);parent_py.write_text(PARENT);holder_py.write_text(HOLDER)
                fx=s.FixtureOverrides(event_wall_s=30,aggregate_cpu_soft_s=120,aggregate_cpu_hard_s=130,cpu_margin_s=2,
                    interpreters=(sys.executable,),poll_s=.03,gpu_interval_s=.03,source_interval_s=.05,exit_wait_s=3)
                common=dict(schema=s.SCHEMA_CONFIG,run_dir=str(run),event_ids=list(s.EVENT_IDS),**fx.policy,
                    gpu_uuid=UUID,expected_sha256={str(r.BASE):r.BASE_SHA},expected_model_entry=ENTRY)
                old=dict(common,mode='spawn',state_path=str(ctl/'old_state.json'),exit_path=str(ctl/'old_exit.json'),
                    environment={},command=[sys.executable,'-I','-B',str(model_py),'--entry',ENTRY,'--run-dir','{run}',
                                          '--events',str(event_count)])
                old_cfg=ctl/'old_config.json';old_raw=json.dumps(old).encode();old_cfg.write_bytes(old_raw)
                parent=subprocess.Popen([sys.executable,'-I','-B',str(parent_py),str(r.BASE),str(old_cfg)],
                    stdin=subprocess.DEVNULL,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,start_new_session=True)
                parent_birth=s.read_proc_stat(parent.pid).start_ticks
                holder=None;holder_birth=None;child_pid=child_birth=None;guard=thread=None;outcome=[]
                try:
                    prior=wait_for(lambda:(lambda p:p if p and p.get('status')=='paused:device_monitor_unavailable'
                        and p.get('event_clock',{}).get('resolved') else None)(read_json(old['state_path'])),
                        'original real-parent telemetry hold')
                    child_pid,child_birth=prior['model']['pid'],prior['model']['start_ticks']
                    holder_pid,holder_birth=parent.pid,parent_birth
                    holder_cfg,holder_sha,holder_state=old_cfg,hashlib.sha256(old_raw).hexdigest(),old['state_path']
                    if chain:
                        holder_cfg=ctl/'holder_config.json';holder_state=str(ctl/'holder_state.json')
                        holder_data=dict(prior_state=old['state_path'],run_dir=str(run),state_path=holder_state,
                                         retirement_path=str(ctl/'holder_retired.json'))
                        holder_raw=json.dumps(holder_data).encode();holder_cfg.write_bytes(holder_raw)
                        holder_sha=hashlib.sha256(holder_raw).hexdigest()
                        holder=subprocess.Popen([sys.executable,'-I','-B',str(holder_py),str(CONTROL),str(holder_cfg)],
                            stdin=subprocess.DEVNULL,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,start_new_session=True)
                        holder_pid,holder_birth=holder.pid,s.read_proc_stat(holder.pid).start_ticks
                        prior=wait_for(lambda:(lambda p:p if p and p.get('event_clock',{}).get('pause_count')==2
                            else None)(read_json(holder_state)),'distinct holder second telemetry pause')
                        self.assertEqual(s.read_proc_stat(parent.pid).state,'T')
                    request=dict(holder=dict(pid=holder_pid,start_ticks=holder_birth),
                        holder_cmdline_sha256=hashlib.sha256(Path(f'/proc/{holder_pid}/cmdline').read_bytes()).hexdigest(),
                        holder_state_path=holder_state,holder_config_sha256=holder_sha,pause_utc=prior['pause']['utc'],
                        holder_config_path=str(holder_cfg),request_path=str(ctl/'request.json'))
                    Path(request['request_path']).write_text(json.dumps(request))
                    hashes={**common['expected_sha256'],str(holder_cfg):holder_sha,
                            request['request_path']:hashlib.sha256(Path(request['request_path']).read_bytes()).hexdigest()}
                    doc=dict(common,expected_sha256=hashes,mode='attach',state_path=str(ctl/'new_state.json'),
                        exit_path=str(ctl/'new_exit.json'),arm_path=str(ctl/'arm.json'),model_pid=child_pid,
                        model_start_ticks=child_birth,old_parent_pid=parent.pid,old_parent_start_ticks=parent_birth)
                    guard=r.RecoverySupervisor(s.build_config(doc,'attach',fixture=fx),request,gpu_probe=healthy)
                    def body():
                        try:outcome.append(guard.run())
                        except BaseException as exc:outcome.append(exc)
                    thread=threading.Thread(target=body,daemon=True);thread.start()
                    wait_for(lambda:guard.phase=='shadow' and guard.ready,'two spaced actual healthy observations')
                    self.assertGreaterEqual(guard.telemetry.samples,2)
                    self.assertEqual(guard.signal_journal,[],'no arm means no signal')
                    self.assertEqual(s.read_proc_stat(child_pid).state,'T')
                    self.assertNotEqual(s.read_proc_stat(holder_pid).state,'T')
                    counter=read_json(run/'model/progress.json')['counters']['evolve_calls']
                    s.write_exclusive(doc['arm_path'],guard._arm_template())
                    wait_for(lambda:guard.resume_count==1,'one authorized same-process telemetry recovery')
                    self.assertEqual(s.read_proc_stat(holder_pid).state,'T')
                    self.assertEqual(s.read_proc_stat(parent.pid).state,'T')
                    child=s.read_proc_stat(child_pid)
                    self.assertEqual((child.start_ticks,child.ppid),(child_birth,parent.pid))
                    wait_for(lambda:read_json(run/'model/progress.json')['counters']['evolve_calls']>counter,'resumed same-child heartbeat')
                    order=[(e['target'],e['signal']) for e in guard.signal_journal]
                    self.assertEqual(order[:2],[('superseded_holder','SIGSTOP'),('model_group','SIGCONT')])
                    self.assertFalse((run/'exit.json').exists())
                    if chain:self.assertFalse((ctl/'holder_retired.json').exists())
                    (run/'finish_fixture').touch();thread.join(timeout=8)
                    self.assertFalse(thread.is_alive());self.assertEqual(outcome,[0])
                    parent.wait(timeout=5)
                    self.assertEqual(read_json(run/'exit.json')['pid'],child_pid)
                    self.assertTrue(read_json(run/'exit.json')['reaped'])
                    self.assertEqual(read_json(run/'exit.json')['termination_reason'],'device_monitor_unavailable')
                    effective=read_json(doc['exit_path'])
                    self.assertTrue(effective['success']);self.assertTrue(effective['reaping']['original_popen_verified'])
                    self.assertEqual(effective['reaping']['real_parent_pid'],parent.pid)
                    self.assertIsNone(s.read_proc_stat(child_pid))
                    self.assertEqual(guard.resume_count,1)
                    if chain:
                        holder.wait(timeout=5)
                        retired=read_json(ctl/'holder_retired.json')
                        self.assertIn(retired['model_state'],('Z',None))
                        self.assertTrue(guard.holder_retirement['only_after_model_exit'])
                    else:self.assertIsNone(guard.holder_retirement)
                finally:
                    if guard:guard.request_stop(signal.SIGTERM)
                    if child_pid:
                        st=s.read_proc_stat(child_pid)
                        if st and st.start_ticks==child_birth and st.ppid==parent.pid and st.pgrp==child_pid:
                            try:os.killpg(child_pid,signal.SIGKILL)
                            except ProcessLookupError:pass
                    if thread:thread.join(timeout=4)
                    for proc,birth in ((holder,holder_birth),(parent,parent_birth)):
                        if proc is None:continue
                        st=s.read_proc_stat(proc.pid)
                        if st and st.start_ticks==birth:
                            if st.state=='T':os.kill(proc.pid,signal.SIGCONT)
                            try:proc.wait(timeout=4)
                            except subprocess.TimeoutExpired:os.kill(proc.pid,signal.SIGKILL);proc.wait(timeout=4)
                    if thread:thread.join(timeout=3)
        finally:s.EVENT_IDS=original_events

    def test_three_events_holder_is_the_original_popen_parent(self):
        self.actual_handoff(3,False)

    def test_four_events_distinct_holder_and_original_popen_reaper(self):
        self.actual_handoff(4,True)


class TelemetryTests(unittest.TestCase):
    def test_three_actual_failures_or_thirty_second_outage(self):
        t=r.Telemetry();t.observe(False,0,1);self.assertFalse(t.unavailable(1))
        t.observe(False,2,3);self.assertFalse(t.unavailable(29.999));self.assertTrue(t.unavailable(30))
        t.observe(False,4,5);self.assertTrue(t.unavailable(5))
        t.observe(True,6,7);self.assertFalse(t.unavailable(100));self.assertEqual(t.failures,0)

    def test_two_healthy_actual_samples_spaced_and_no_intervening_failure(self):
        t=r.Telemetry();t.observe(True,0,0);self.assertFalse(t.ready(0))
        t.observe(True,.5,.5);self.assertFalse(t.ready(.5))
        t.observe(True,1,1);self.assertTrue(t.ready(1));self.assertFalse(t.ready(12))
        t.observe(False,2,2);self.assertFalse(t.ready(2))
        t.observe(True,3,3);self.assertFalse(t.ready(3))
        t.observe(True,4,4);self.assertTrue(t.ready(4))

    def probe_guard(self,probe):
        g=object.__new__(r.RecoverySupervisor);g.cfg=SimpleNamespace(gpu_uuid=UUID,gpu_interval_s=2,device_limit_mib=100)
        g.gpu_last=None;g.gpu_probe=probe;g.telemetry=r.Telemetry()
        g.resources=dict(peak_driver_device_bytes=0)
        return g

    def test_cached_gpu_calls_do_not_count_and_actual_memory_limit_is_immediate(self):
        probe=Mock(side_effect=OSError('fixture probe'));g=self.probe_guard(probe)
        with patch.object(r.time,'monotonic',return_value=1):
            for _ in range(10):g._g_gpu([])
        self.assertEqual((probe.call_count,g.telemetry.samples,g.telemetry.failures),(1,1,1))
        g=self.probe_guard(lambda uuid:s.GpuReading(uuid,101,0,'CPU FIXTURE'))
        with patch.object(r.time,'monotonic',return_value=3):
            triggers=[];g._g_gpu(triggers)
        self.assertEqual(triggers[0][0],'driver_device_limit')

    def test_outage_deadline_crossing_during_successful_query_is_not_erased(self):
        g=self.probe_guard(healthy);g.telemetry.observe(False,0,12);g.telemetry.observe(False,14,26)
        with patch.object(r.time,'monotonic',side_effect=[28,38]):
            triggers=[];g._g_gpu(triggers)
        self.assertTrue(any(x[0]=='device_monitor_unavailable' for x in triggers),
                        'the30s deadline crossed while the next bounded query was in flight')


class ClockTests(unittest.TestCase):
    def clock(self):
        clock=r.CarriedClock(('wind_1','water_1','wind_2','water_2'),144000,1000)
        clock.observe(clock.event_ids[:3],dict(wind_1=1010,water_1=1020,wind_2=1030),200000,100)
        prior=dict(resolved=True,paused=True,expired=False,flags=[],event_ids=list(clock.event_ids),
            accepted_prefix=list(clock.event_ids[:3]),current_event_id='water_2',elapsed_active_s=28.,pause_count=2,
            pauses=[dict(reason='device_monitor_unavailable',event_id='water_2',start_utc=s.iso_from_epoch(1050),end_utc=s.iso_from_epoch(1100)),
                    dict(reason='device_monitor_unavailable',event_id='water_2',start_utc=s.iso_from_epoch(1110),end_utc=None)],
            completed=[dict(event_id=x,active_wall_s=9.999) for x in clock.event_ids[:3]])
        return clock,prior

    def test_two_pauses_signed_authoritative_carry_and_future_completed_event(self):
        clock,prior=self.clock();r.restore_clock(clock,prior,200000,100)
        self.assertEqual(len(clock.pauses),2);self.assertLess(clock.adjustment,0)
        self.assertAlmostEqual(clock.elapsed(100),28.0005,places=7)
        self.assertAlmostEqual(clock.elapsed(110),28.0005,places=7)
        clock.resume(200010,110)
        self.assertAlmostEqual(clock.elapsed(120),38.0005,places=7)
        clock.observe(clock.event_ids,dict(water_2=200020),200020,120)
        snapshot=clock.snapshot(200020,120);rows={x['event_id']:x for x in snapshot['completed']}
        self.assertEqual(rows['wind_1']['active_wall_s'],9.999)
        self.assertGreaterEqual(rows['water_2']['active_wall_s'],38.0005)
        self.assertEqual(snapshot['current_start_epoch'],1030.)

    def test_clock_refuses_truncation_prefix_changes_overlaps_and_expired_budget(self):
        for kind in ('truncated','prefix','overlap','expired'):
            with self.subTest(kind=kind):
                clock,prior=self.clock()
                if kind=='truncated':prior['pause_count']=3
                elif kind=='prefix':prior['accepted_prefix']=['wind_1']
                elif kind=='overlap':prior['pauses'][1]['start_utc']=s.iso_from_epoch(1099)
                else:prior['elapsed_active_s']=144001
                with self.assertRaises(s.Refusal):r.restore_clock(clock,prior,200000,100)


class RecoveryGateTests(unittest.TestCase):
    def guard(self,root):
        g=object.__new__(r.RecoverySupervisor);g.cfg=SimpleNamespace(run_dir=str(root));g.model_pid=101;g.parent_pid=102
        g.pause=dict(reason='device_monitor_unavailable',auto_resume=True,additional_reasons=[])
        g.violations=[];g.errors=[];g.hold_error=False;g.stop_signal=None;g.parent_lost=False
        g.clock=SimpleNamespace(resolved=True,resume=Mock(),elapsed=Mock(return_value=10))
        g.telemetry=r.Telemetry();now=time.monotonic();g.telemetry.observe(True,now-2,now-2);g.telemetry.observe(True,now,now)
        g.resources=dict(gpu=dict(ok=True));g.pause_history=[];g.resume_count=0
        g._g_cpu=Mock();g._evaluate=Mock(return_value=[]);g._g_source=Mock();g._g_gpu=Mock()
        g._pause_model=Mock();g._signal=Mock();g._holder=Mock();g._attach_mismatches=Mock(return_value=[]);g._journal=Mock()
        return g

    def test_nontelemetry_guards_and_cancellation_block_auto_resume(self):
        with tempfile.TemporaryDirectory() as temp:
            for reason in ('source_changed','aggregate_cpu_limit','driver_device_limit','rss_limit','log_limit','event_wall_limit','cancel'):
                with self.subTest(reason=reason):
                    g=self.guard(Path(temp))
                    if reason=='cancel':g.stop_signal=signal.SIGTERM
                    else:g._evaluate.return_value=[(reason,'CPU fixture')]
                    with patch.object(s.Supervisor,'_owner_guards'),patch.object(s,'read_proc_stat',return_value=SimpleNamespace(state='T')):
                        g._owner_guards(SimpleNamespace(state='T'))
                    g._signal.assert_not_called();g.clock.resume.assert_not_called()

    def test_one_bad_actual_query_at_final_gate_keeps_child_stopped(self):
        with tempfile.TemporaryDirectory() as temp:
            g=self.guard(Path(temp))
            def bad(rows,force=False):
                now=time.monotonic();g.telemetry.observe(False,now,now);g.resources['gpu']['ok']=False
            g._g_gpu.side_effect=bad
            with patch.object(s.Supervisor,'_owner_guards'),patch.object(s,'read_proc_stat',return_value=SimpleNamespace(state='T')):
                g._owner_guards(SimpleNamespace(state='T'))
            g._signal.assert_not_called();g.clock.resume.assert_not_called()
            self.assertEqual(g.telemetry.failures,1,'one tolerated failure must still block automatic CONT')

    def test_native_error_record_blocks_healthy_telemetry_resume(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);(root/'model').mkdir();(root/'model/failure.json').write_text('{"fixture":true}')
            g=self.guard(root)
            with patch.object(s.Supervisor,'_owner_guards'),patch.object(s,'read_proc_stat',return_value=SimpleNamespace(state='T')):
                g._owner_guards(SimpleNamespace(state='T'))
            g._signal.assert_not_called();g.clock.resume.assert_not_called()


class ErrorPathTests(unittest.TestCase):
    def owner(self):
        g=object.__new__(r.RecoverySupervisor)
        g.model_pid,g.model_start=10001,'11';g.parent_pid,g.parent_start=10002,'22'
        g.holder_pid,g.holder_start=10003,'33';g.phase='owner';g.exit_seen=0
        g.pause=None;g.initial_installed=False;g.parent_lost=False;g.hold_error=False
        g.errors=[];g.error_counts={};g.violations=[]
        g._prior=Mock(side_effect=AssertionError('existing error/hold must not install inherited pause'))
        g._owner_guards=Mock();g._pause_model=Mock();g._signal=Mock();g._journal=Mock()
        g._holder=Mock(return_value=SimpleNamespace(state='T'))
        return g

    @staticmethod
    def model(g,ppid):
        return s.ProcStat(g.model_pid,'R',ppid,g.model_pid,g.model_pid,0,0,g.model_start)

    def test_holder_loss_still_reaches_real_parent_loss_and_require_parent_false_stop(self):
        g=self.owner();g._holder.side_effect=s.Refusal('fixture holder disappeared')
        model=self.model(g,99999)  # Synthetic reparenting; no orphan is created.
        with patch.object(s,'read_proc_stat',side_effect=lambda pid:model if pid==g.model_pid else None):
            g._owner_attach()
        self.assertTrue(g.parent_lost)
        calls=g._pause_model.call_args_list
        self.assertTrue(any(c.args[0]=='supervisor_chain_error' for c in calls))
        self.assertTrue(any(c.args[0]=='old_parent_lost' and c.kwargs.get('require_parent') is False for c in calls),
                        'vendor must still reach its orphan-safe group-stop authentication')
        g._owner_guards.assert_called_once_with(model)
        g._prior.assert_not_called();g._signal.assert_not_called()

    def test_handoff_holder_or_reaper_failure_falls_into_owner_safety_path(self):
        for lost in ('holder','reaper'):
            with self.subTest(lost=lost):
                g=self.owner();g.phase='handoff_pending';g._owner_attach=Mock();g._hold_error=Mock()
                if lost=='holder':g._holder.side_effect=s.Refusal('fixture holder disappeared')
                with patch.object(s,'read_proc_stat',return_value=None):g._tick_attach()
                self.assertEqual(g.phase,'owner');g._owner_attach.assert_called_once()
                g._hold_error.assert_called_once()
                if lost=='reaper':g._pause_model.assert_called_once()

    def test_new_sticky_pause_or_error_is_never_overwritten_by_inherited_pause(self):
        for existing in ('pause','error'):
            with self.subTest(existing=existing):
                g=self.owner();pause=dict(reason='source_changed',auto_resume=False,additional_reasons=[])
                if existing=='pause':g.pause=pause
                else:g.errors=[dict(kind='fixture new error')]
                model=self.model(g,g.parent_pid)
                parent=s.ProcStat(g.parent_pid,'T',1,g.parent_pid,g.parent_pid,0,0,g.parent_start)
                with patch.object(s,'read_proc_stat',side_effect=lambda pid:model if pid==g.model_pid else parent):
                    g._owner_attach()
                if existing=='pause':self.assertIs(g.pause,pause)
                g._prior.assert_not_called();g._owner_guards.assert_called_once_with(model)
                self.assertFalse(g.initial_installed)

    def shadow(self,root):
        g=object.__new__(r.RecoverySupervisor);g.phase='shadow';g.stop_signal=None
        g.model_pid,g.parent_pid,g.holder_pid=10001,10002,10003
        g.cfg=SimpleNamespace(run_dir=str(root/'run'),arm_path=str(root/'arm.json'))
        (root/'run').mkdir();g.resources={};g.errors=[];g.violations=[];g.hold_error=False
        g.clock=SimpleNamespace(resolved=True);g.telemetry=SimpleNamespace(ready=lambda now:True)
        g._attach_mismatches=Mock(return_value=[]);g._holder=Mock(return_value=SimpleNamespace(state='S'))
        g._prior=Mock();g._evaluate=Mock(return_value=[]);g._stop_holder=Mock();g._journal=Mock()
        g._arm_template=Mock(return_value=dict(schema='CPU_FIXTURE_ARM',allow_handoff=True))
        return g

    @staticmethod
    def kernel_limit(pid,which):
        return {r.resource.RLIMIT_FSIZE:(s.FILE_LIMIT_BYTES,s.FILE_LIMIT_BYTES),
                r.resource.RLIMIT_NOFILE:(s.NOFILE_LIMIT,s.NOFILE_LIMIT),
                r.resource.RLIMIT_CORE:(s.CORE_LIMIT,s.CORE_LIMIT)}[which]

    def test_shadow_errors_violations_or_hold_error_prevent_armed_handoff(self):
        for kind in ('errors','violations','hold_error'):
            with self.subTest(kind=kind),tempfile.TemporaryDirectory() as temp:
                g=self.shadow(Path(temp))
                setattr(g,kind,True if kind=='hold_error' else [dict(reason='fixture')])
                Path(g.cfg.arm_path).write_text(json.dumps(g._arm_template()))
                with patch.object(s,'read_proc_stat',return_value=SimpleNamespace(state='T')),patch.object(
                        r.resource,'prlimit',side_effect=self.kernel_limit):g._shadow()
                self.assertFalse(g.ready);self.assertEqual(g.phase,'shadow')
                g._stop_holder.assert_not_called()

    def test_partial_or_unreadable_arm_is_nonfatal_and_sends_no_signal(self):
        for kind in ('partial','unreadable'):
            with self.subTest(kind=kind),tempfile.TemporaryDirectory() as temp:
                g=self.shadow(Path(temp));Path(g.cfg.arm_path).write_text('{"schema":')
                with patch.object(s,'read_proc_stat',return_value=SimpleNamespace(state='T')),patch.object(
                        r.resource,'prlimit',side_effect=self.kernel_limit):
                    if kind=='unreadable':
                        with patch.object(s,'read_bounded',side_effect=PermissionError('fixture arm')):g._shadow()
                    else:g._shadow()
                self.assertTrue(g.arm_problems);self.assertEqual(g.phase,'shadow')
                g._stop_holder.assert_not_called()

    def test_missing_historical_holder_cannot_bypass_real_parent_reaping(self):
        g=self.owner();g.holder_retirement=None;g._holder.side_effect=s.Refusal('fixture retired holder absent')
        g._hold_error=Mock();g._model_status=Mock(return_value='zombie')
        with patch.object(s,'read_proc_stat',return_value=SimpleNamespace(state='Z')),patch.object(
                r.os,'kill') as signals,patch.object(s.Supervisor,'_finishing_attach',return_value='real_parent_reap') as base:
            result=g._finishing_attach()
        self.assertEqual(result,'real_parent_reap');base.assert_called_once_with()
        self.assertTrue(g.holder_retirement['failed']);g._hold_error.assert_called_once()
        signals.assert_not_called()


if __name__=='__main__':unittest.main(verbosity=2)
