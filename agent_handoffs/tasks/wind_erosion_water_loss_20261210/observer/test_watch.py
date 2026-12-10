"""Bounded synthetic metadata tests; no actual process, GPU, model or queue."""
from contextlib import contextmanager
from pathlib import Path
import copy
import hashlib
import importlib.util
import io
import json
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

SPEC = importlib.util.spec_from_file_location('wind_loss_observer_test', Path(__file__).with_name('watch.py'))
w = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(w)
outer = w
w = outer.n
w.LOCK = "b"*64
w.INPUTS = "c"*64


def write(path, value):
    Path(path).write_text(json.dumps(value))


@contextmanager
def fixture():
    with tempfile.TemporaryDirectory(prefix='null1080_watch_fixture_') as temporary:
        root = Path(temporary).resolve()
        output = root / 'observer'
        output.mkdir()
        run = root / 'run'
        (run / 'model').mkdir(parents=True)
        with patch.multiple(w, TASK=root, OUTPUT_DIR=output, RUN=str(run)):
            c = dict(schema=w.SCHEMA, case_id=w.CASE_ID, task_dir=str(output), run_dir=str(run),
                guard_state=str(root/'guard_state_LOCAL_ONLY.json'), guard_exit=str(root/'guard_exit_LOCAL_ONLY.json'),
                guard=dict(pid=90001, start_ticks='101'), model=dict(pid=90002, start_ticks='102'),
                guard_config_sha256='a'*64, gpu_uuid=w.UUID, lock_sha256=w.LOCK,
                inputs_sha256=w.INPUTS, profile=w.PROFILE, event_ids=list(w.EVENTS), thread_id=w.v.THREAD,
                codex=str(Path(sys.executable).resolve()))
            guard = dict(schema='masy.per_event_supervision.state.v1',
                supervisor={**c['guard'], 'config_sha256':c['guard_config_sha256']}, model=c['model'],
                run_dir=str(run), gpu_uuid=w.UUID, pause=None, hold_error=False, errors=[], violations=[],
                policy=dict(fixture=False, event_ids=list(w.EVENTS), **w.v.LIMITS,
                    telemetry_recovery=dict(w.v.TELEMETRY_POLICY)))
            result = dict(complete=True, physical_complete=True, movie_history_complete=True,
                profile=w.PROFILE, accepted_events=[dict(event_id=e) for e in w.EVENTS],
                source_lock=dict(lock_sha256=w.LOCK), input_manifest_sha256=w.INPUTS)
            exited = dict(guard, schema='masy.per_event_supervision.exit.v1', success=True,
                sources_unchanged_at_exit=True, model_exit_code=0,
                reaping=dict(method='supervisor_popen_wait', verified=True, exit_code=0, model_process_absent_after=True),
                event_clock=dict(accepted_prefix=list(w.EVENTS)))
            yield root, output, c, guard, result, exited


class NullWatchTests(unittest.TestCase):
    def args(self, root, config):
        path = root/'watch_config.json'
        raw = json.dumps(config).encode()
        path.write_bytes(raw)
        return ['--config',str(path),'--config-sha256',hashlib.sha256(raw).hexdigest()]

    def complete(self, c, guard, result, exited):
        write(c['guard_state'],guard)
        write(c['guard_exit'],exited)
        write(Path(c['run_dir'])/'model/result.json',result)

    def test_accepted_observer_source_is_pinned_and_private(self):
        self.assertEqual(hashlib.sha256(w.BASE.read_bytes()).hexdigest(),w.BASE_SHA)
        self.assertEqual(w.v.SCHEMA,w.SCHEMA)
        self.assertIs(w.v.validate_config,w.validate_config)
        self.assertIs(w.v.terminal,w.terminal)
        self.assertIs(w.v.callback_message,w.callback_message)
        self.assertEqual(w.v._pause_duration(dict(utc='garbage')),0.)

    def test_exact_null_scope_external_hash_births_and_directory(self):
        with fixture() as (root,_,c,_,_,_):
            w.validate_config(c)
            for key,value in (('case_id','gpu1'),('gpu_uuid','GPU-other'),('inputs_sha256','0'*64),
                    ('lock_sha256','0'*64),('event_ids',w.EVENTS[:-1]),('guard_state',str(root/'other.json')),
                    ('guard',dict(pid=True,start_ticks='1')),('model',dict(pid=90001,start_ticks='101'))):
                with self.subTest(key=key),self.assertRaises(ValueError):
                    w.validate_config(dict(c,**{key:value}))
            args=self.args(root,c)
            with patch.object(w.v.subprocess,'run') as queue,self.assertRaisesRegex(ValueError,'external SHA256'):
                w.main(args[:-1]+['0'*64])
            queue.assert_not_called()

    def test_native_failure_precedes_guard_and_process_reads(self):
        with fixture() as (_,_,c,_,_,_):
            write(Path(c['run_dir'])/'model/failure.json',dict(error_type='SyntheticNativeFailure'))
            with patch.object(w.v,'process_state') as process:
                self.assertEqual(w.terminal(c)[0],'native_failure')
            process.assert_not_called()

    def test_recoverable_telemetry_pause_is_not_terminal_but_real_guards_are(self):
        with fixture() as (_,_,c,guard,_,_):
            guard['pause']=dict(reason='device_monitor_unavailable',auto_resume=True,additional_reasons=[],utc='garbage')
            write(c['guard_state'],guard)
            with patch.object(w.v,'process_state',return_value='S'):
                self.assertIsNone(w.terminal(c)[0])
                for mutate in (lambda x:x['pause'].update(auto_resume=False),
                        lambda x:x.update(violations=[dict(reason='rss_limit')]),
                        lambda x:x.update(errors=['monitor_error']),
                        lambda x:x['pause'].update(additional_reasons=['source_changed'])):
                    changed=copy.deepcopy(guard);mutate(changed);write(c['guard_state'],changed)
                    self.assertEqual(w.terminal(c)[0],'guard_hold')

    def test_completion_requires_exact_native_provenance_and_fresh_popen_reaping(self):
        with fixture() as (_,_,c,guard,result,exited):
            self.complete(c,guard,result,exited)
            for state in ('R','T','Z'):
                with patch.object(w.v,'process_state',return_value=state):
                    self.assertEqual(w.terminal(c),(None,None))
            with patch.object(w.v,'process_state',return_value=None):
                self.assertEqual(w.terminal(c)[0],'completion_evidence')
                for name,mutate in (
                    ('missing_event',lambda r,e:r['accepted_events'].pop()),
                    ('wrong_lock',lambda r,e:r['source_lock'].update(lock_sha256='0'*64)),
                    ('wrong_input',lambda r,e:r.update(input_manifest_sha256='0'*64)),
                    ('incomplete_movie',lambda r,e:r.update(movie_history_complete=False)),
                    ('wrong_profile',lambda r,e:r.update(profile='other')),
                    ('wrong_birth',lambda r,e:e['model'].update(start_ticks='other')),
                    ('old_attach_reaping',lambda r,e:e['reaping'].update(method='original_parent_wait')),
                    ('no_reaping',lambda r,e:e['reaping'].update(verified=False)),
                    ('bad_popen_exit',lambda r,e:e['reaping'].update(exit_code=1)),
                    ('bool_popen_exit',lambda r,e:e['reaping'].update(exit_code=False)),
                    ('model_still_present',lambda r,e:e['reaping'].update(model_process_absent_after=False)),
                    ('wrong_limit',lambda r,e:e['policy'].update(event_wall_s=999999)),
                    ('wrong_telemetry',lambda r,e:e['policy']['telemetry_recovery'].update(healthy_reads=1)),
                    ('source_changed',lambda r,e:e.update(sources_unchanged_at_exit=False))):
                    with self.subTest(reason=name):
                        rr,ee=copy.deepcopy(result),copy.deepcopy(exited);mutate(rr,ee)
                        self.complete(c,guard,rr,ee)
                        self.assertEqual(w.terminal(c)[0],'terminal_evidence_needs_diagnosis')

    def test_publication_race_rechecks_before_missing_supervisor(self):
        with fixture() as (_,_,c,guard,result,exited):
            self.complete(c,guard,result,exited)
            actual=w.v.read_json;reads=[]
            def late(path,**kwargs):
                if str(path)==c['guard_exit']:
                    reads.append(path)
                    if len(reads)==1:return None
                return actual(path,**kwargs)
            with patch.object(w.v,'read_json',side_effect=late),patch.object(w.v,'process_state',return_value=None):
                self.assertEqual(w.terminal(c)[0],'completion_evidence')
            self.assertEqual(len(reads),2)

    def test_missing_supervisor_is_not_native_failure_or_completion(self):
        with fixture() as (_,_,c,guard,_,_):
            write(c['guard_state'],guard)
            with patch.object(w.v,'process_state',return_value=None):
                self.assertEqual(w.terminal(c)[0],'supervisor_missing')

    def test_only_one_terminal_callback_and_no_relaunch_of_existing_watch(self):
        with fixture() as (root,output,c,guard,result,exited):
            self.complete(c,guard,result,exited)
            with patch.object(w.v,'own_identity',return_value=dict(pid=80001,start_ticks='1')),patch.object(
                    w.v,'process_state',return_value=None),patch.object(w.v.subprocess,'run',
                    return_value=subprocess.CompletedProcess(['synthetic'],0)) as queue:
                args=self.args(root,c);w.main(args)
                with self.assertRaises(ValueError):w.main(args)
            queue.assert_called_once()
            message=queue.call_args.args[0][5]
            self.assertIn('separately reporting wind_erosion_loss_m3',message)
            self.assertIn('scenario movies',message)
            self.assertIn('After independently verifying all three events physically complete',message)
            state=json.loads((output/w.v.OUTPUTS[1]).read_text())
            self.assertEqual(state['terminal_callback_attempts'],1)
            self.assertFalse(state['physical_completion_claimed'])
            self.assertEqual(state['model_actions'],0)
            self.assertTrue(state['queue_is_not_delivery'])

    def test_long_or_badly_dated_telemetry_pause_keeps_watching_without_info_callback(self):
        for utc in ('2000-01-01T00:00:00+00:00','naive','garbage',None):
            with self.subTest(utc=utc),fixture() as (root,output,c,_,_,_):
                evidence=dict(recoverable_pause=dict(reason='device_monitor_unavailable',auto_resume=True,utc=utc))
                with patch.object(w.v,'own_identity',return_value=dict(pid=80001,start_ticks='1')),patch.object(
                        w.v,'terminal',side_effect=[(None,evidence)]*4+[('native_failure',{'synthetic':True})]) as poll,patch.object(
                        w.v.time,'sleep'),patch.object(w.v.subprocess,'run',
                        return_value=subprocess.CompletedProcess(['synthetic'],0)) as queue:
                    w.main(self.args(root,c))
                self.assertEqual(poll.call_count,5);queue.assert_called_once()
                self.assertFalse((output/w.v.OUTPUTS[6]).exists())

    def test_nonfinite_evidence_is_bounded_monitoring_error(self):
        for raw in ('NaN','Infinity','-Infinity','1e999'):
            with self.subTest(raw=raw),fixture() as (root,output,c,_,_,_):
                (Path(c['run_dir'])/'model/failure.json').write_text('{"error_detail":'+raw+'}')
                with patch.object(w.v,'own_identity',return_value=dict(pid=80001,start_ticks='1')),patch.object(
                        w.v,'terminal',wraps=w.terminal) as poll,patch.object(w.v.time,'sleep'),patch.object(w.v.subprocess,'run',
                        return_value=subprocess.CompletedProcess(['synthetic'],0)) as queue:
                    w.main(self.args(root,c))
                self.assertEqual(poll.call_count,3);queue.assert_called_once()
                self.assertEqual(json.loads((output/w.v.OUTPUTS[1]).read_text())['kind'],'monitoring_error')

    def test_timeout_records_owned_callback_cleanup_without_delivery_claim(self):
        with fixture() as (root,output,c,_,_,_):
            with patch.object(w.v,'own_identity',return_value=dict(pid=80001,start_ticks='1')),patch.object(
                    w.v,'terminal',return_value=('native_failure',{'synthetic':True})),patch.object(
                    w.v.subprocess,'run',side_effect=subprocess.TimeoutExpired('synthetic',45)) as queue:
                w.main(self.args(root,c))
            queue.assert_called_once()
            self.assertIs(queue.call_args.kwargs['stdin'],subprocess.DEVNULL)
            state=json.loads((output/w.v.OUTPUTS[1]).read_text())
            self.assertEqual(state['status'],'callback_failed')
            self.assertTrue(state['callback_reaped'])
            self.assertTrue(state['queue_is_not_delivery'])

    def test_unavailable_output_storage_still_attempts_one_callback(self):
        with fixture() as (root,output,c,_,_,_):
            args=self.args(root,c);opened=Path.open;written=Path.write_text
            def fail_open(path,mode='r',*a,**kw):
                if ('x' in mode or 'w' in mode) and path.parent==output:
                    raise OSError('synthetic output storage unavailable')
                return opened(path,mode,*a,**kw)
            def fail_write(path,*a,**kw):
                if path.parent==output:raise OSError('synthetic output storage unavailable')
                return written(path,*a,**kw)
            with patch.object(w.v,'own_identity',return_value=dict(pid=80001,start_ticks='1')),patch.object(
                    Path,'open',new=fail_open),patch.object(Path,'write_text',new=fail_write),patch.object(
                    w.v.sys,'stderr',new=io.StringIO()),patch.object(w.v.subprocess,'run',
                    return_value=subprocess.CompletedProcess(['synthetic'],0)) as queue:
                w.main(args)
            queue.assert_called_once()
            self.assertIn('could not be persisted',queue.call_args.args[0][5])


if __name__=='__main__':
    unittest.main()
