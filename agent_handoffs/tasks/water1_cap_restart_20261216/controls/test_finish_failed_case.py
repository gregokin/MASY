"""Real owned dummy processes exercise failure-handler custody; no model/GPU."""
from pathlib import Path
import hashlib
import importlib.util
import json
import os
import signal
import subprocess
import sys
import tempfile
import time
import unittest

CONTROL = Path(__file__).with_name('finish_failed_case.py')
PARENT_CODE = r"""
from pathlib import Path
import json,os,signal,subprocess,sys,time
r=Path(sys.argv[1]);delay=sys.argv[2]
child_code='import os,signal,time,sys;os.kill(os.getpid(),signal.SIGSTOP);time.sleep(float(sys.argv[1]));sys.exit(7)'
c=subprocess.Popen([sys.executable,'-c',child_code,delay],start_new_session=True)
birth=lambda pid:Path('/proc/'+str(pid)+'/stat').read_text().rsplit(')',1)[1].split()[19]
(r/'births.json').write_text(json.dumps(dict(parent=[os.getpid(),birth(os.getpid())],model=[c.pid,birth(c.pid)])))
code=c.wait()
e=dict(pid=c.pid,start_ticks=json.loads((r/'births.json').read_text())['model'][1],exit_code=code,reaped=True)
(r/'full_restart_01_LOCAL_ONLY/exit.json').write_text(json.dumps(e))
(r/'guard_exit_LOCAL_ONLY.json').write_text(json.dumps(dict(reaping=dict(verified=True,method='supervisor_popen_wait'))))
"""
WORKER = r"""
from pathlib import Path
import hashlib,importlib.util,json,sys
control,root,mode=sys.argv[1:]
p=Path(root);s=importlib.util.spec_from_file_location('owned_control_under_test',control)
m=importlib.util.module_from_spec(s);s.loader.exec_module(m)
old=p/'old';birth=json.loads((old/'births.json').read_text())
m.TASK=p;m.OLD=old;m.RUN=old/'full_restart_01_LOCAL_ONLY'
m.PARENT=tuple(birth['parent']);m.MODEL=tuple(birth['model'])
m.CONFIG=hashlib.sha256((old/'guard_config_LOCAL_ONLY.json').read_bytes()).hexdigest()
m.CHECKPOINT=hashlib.sha256((m.RUN/'model/restart/after_01_wind_1.json').read_bytes()).hexdigest()
if mode=='bad_checkpoint':m.CHECKPOINT='0'*64
if mode in ('bad_failure_type','bad_failure_detail','bad_failure_code'):
    failure_path=m.RUN/'model/failure.json'
    failure=json.loads(failure_path.read_text())
    key,value={'bad_failure_type':('error_type','FloatingSoilError'),
        'bad_failure_detail':('error_detail','a different transport failure'),
        'bad_failure_code':('error_code','different_failure')}[mode]
    failure[key]=value;failure_path.write_text(json.dumps(failure))
if mode=='timeout':m.HANDLER_WALL_S=.25
if mode.startswith('journal_'):
    original_write=Path.write_text
    def fail_actions(self, text, *args, **kwargs):
        if self.name=='actions_LOCAL_ONLY.json':
            if mode.startswith('journal_parent_stop') or len(json.loads(text))>=2:
                raise OSError('injected actions journal failure')
        return original_write(self,text,*args,**kwargs)
    Path.write_text=fail_actions
if mode.endswith('_stale'):
    actual_proc=m.proc
    def delayed_state(identity):
        value=actual_proc(identity)
        if value is not None and value['state'] not in ('Z','X'):
            if mode.startswith('journal_parent_stop') and identity==m.PARENT:
                value={**value,'state':'R'}
            elif mode.startswith('journal_model_continue') and identity==m.MODEL:
                value={**value,'state':'T'}
        return value
    m.proc=delayed_state
a=p/'failed_case_finish_acceptance_LOCAL_ONLY.json'
sys.argv=[control,'--acceptance-sha256',hashlib.sha256(a.read_bytes()).hexdigest()]
raise SystemExit(m.main())
"""


def state(pid):
    try:
        return Path('/proc',str(pid),'stat').read_text().rsplit(')',1)[1].split()[0]
    except FileNotFoundError:
        return None


class ActualCustodyTests(unittest.TestCase):
    def one(self, mode):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);old=root/'old';run=old/'full_restart_01_LOCAL_ONLY';model=run/'model'
            (model/'restart').mkdir(parents=True)
            (old/'guard_config_LOCAL_ONLY.json').write_text('{"expected_sha256":{}}')
            (old/'guard_state_LOCAL_ONLY.json').write_text(json.dumps(dict(status='paused:native_failure_record_present',pause=dict(stop_confirmed=True))))
            (model/'failure.json').write_text(json.dumps(dict(error_type='PairedRunError',error_code='water_incomplete',error_detail='water_incomplete: the native event execution cap was reached; a cap is not completion',diagnostics_pending=True,active_event='water_1',physical_complete=False,accepted_events=[dict(event_id='wind_1')])) )
            (model/'progress.json').write_text('{"accepted_events":[{"event_id":"wind_1"}]}')
            (model/'restart/after_01_wind_1.json').write_text('saved-hand-off')
            (root/'failed_case_finish_acceptance_LOCAL_ONLY.json').write_text(json.dumps(dict(accepted=True,unresolved_blocking_findings=[],purpose='finish_verified_failure_handler_before_authorized_restart',references=[])))
            parent=subprocess.Popen([sys.executable,'-B','-c',PARENT_CODE,str(old),'30' if mode=='timeout' or mode.startswith('journal_') else '.01'],start_new_session=True,stdout=subprocess.PIPE,stderr=subprocess.PIPE)
            child=None
            try:
                deadline=time.monotonic()+5
                while not (old/'births.json').exists():
                    self.assertLess(time.monotonic(),deadline);time.sleep(.02)
                birth=json.loads((old/'births.json').read_text());child=birth['model'][0]
                while state(child)!='T':
                    self.assertLess(time.monotonic(),deadline);time.sleep(.02)
                check=subprocess.run([sys.executable,'-B','-c',WORKER,str(CONTROL.resolve()),str(root),mode],capture_output=True,timeout=15)
                result_path=root/'failed_case_finish_01_LOCAL_ONLY/result_LOCAL_ONLY.json'
                if mode=='success':
                    self.assertEqual(check.returncode,0,check.stderr.decode())
                    self.assertTrue(json.loads(result_path.read_text())['genuine_original_parent_reaping'])
                    self.assertEqual(parent.wait(timeout=5),0)
                    self.assertIsNone(state(child))
                    self.assertEqual(json.loads((run/'exit.json').read_text())['exit_code'],7)
                elif mode=='timeout' or mode.startswith('journal_'):
                    self.assertNotEqual(check.returncode,0)
                    result=json.loads(result_path.read_text())
                    self.assertFalse(result['complete'])
                    self.assertEqual(state(child),'T')
                    self.assertNotIn(state(parent.pid),('T','t','Z',None))
                    expected=['SIGSTOP','SIGCONT'] if mode.startswith('journal_parent_stop') else ['SIGSTOP','SIGCONT','SIGSTOP','SIGCONT']
                    self.assertEqual([r['signal'] for r in result['actions']],expected)
                    self.assertEqual(result['restoration_errors'],[])
                    if mode.startswith('journal_'):self.assertTrue(result['journal_errors'])
                else:
                    self.assertNotEqual(check.returncode,0)
                    self.assertFalse(result_path.exists())
                    self.assertEqual(state(child),'T')
                    self.assertNotIn(state(parent.pid),('T','t','Z',None))
            finally:
                # Only fixture-owned dummy processes, never model groups.
                if child is not None and state(child) not in (None,'Z'):
                    os.kill(child,signal.SIGKILL)
                if state(parent.pid) in ('T','t'):os.kill(parent.pid,signal.SIGCONT)
                try:parent.wait(timeout=5)
                except subprocess.TimeoutExpired:parent.kill();parent.wait()
                parent.stdout.close();parent.stderr.close()

    def test_genuine_original_parent_wait(self):
        self.one('success')

    def test_timeout_restores_original_sticky_hold(self):
        self.one('timeout')

    def test_checkpoint_mismatch_sends_no_signals(self):
        self.one('bad_checkpoint')

    def test_journal_failure_after_parent_stop_restores_original_guard(self):
        self.one('journal_parent_stop')

    def test_journal_failure_after_child_continue_restores_both(self):
        self.one('journal_model_continue')

    def test_pending_parent_stop_is_cancelled_despite_stale_running_state(self):
        self.one('journal_parent_stop_stale')

    def test_pending_child_continue_is_cancelled_despite_stale_stopped_state(self):
        self.one('journal_model_continue_stale')

    def test_other_failure_type_sends_no_signals(self):
        self.one('bad_failure_type')

    def test_other_transport_message_sends_no_signals(self):
        self.one('bad_failure_detail')

    def test_other_failure_code_sends_no_signals(self):
        self.one('bad_failure_code')


if __name__=='__main__':
    unittest.main()
