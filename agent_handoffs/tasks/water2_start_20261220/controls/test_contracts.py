"""Control/refusal checks; scalar fixtures never count as native completion evidence."""
from pathlib import Path
import copy
import hashlib
import json
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parent))
import contract as c
import spawn_guard as guard
import worker
import predecessor
import controller


class Contracts(unittest.TestCase):
    def test_guard_projects_only_complete_three_event_import(self):
        for ids in ([],c.PREFIX,c.EVENTS):
            doc = dict(accepted_events=[dict(event_id=n) for n in ids])
            with patch.object(guard,'original_parse',return_value='parsed') as parse:
                self.assertEqual(guard.append_progress(json.dumps(doc).encode(),('water_2',)),'parsed')
                payload = json.loads(parse.call_args.args[0])
                self.assertEqual([row['event_id'] for row in payload['accepted_events']],ids[3:])
        for ids in ([c.PREFIX[0]],c.PREFIX[:2],c.PREFIX[::-1],['water_2'],c.EVENTS+['water_2']):
            with self.subTest(ids=ids),self.assertRaises(guard.s.MetadataError):
                guard.append_progress(json.dumps(dict(accepted_events=[dict(event_id=n) for n in ids])).encode(),('water_2',))

    def test_old_guard_private_namespace_and_budgets(self):
        self.assertEqual(guard.s.EVENT_IDS,('water_2',))
        self.assertEqual(guard.s.PRODUCTION_POLICY,c.POLICY)
        self.assertEqual(c.POLICY['event_wall_s'],200*3600)
        self.assertEqual(c.POLICY['aggregate_cpu_soft_s'],800*3600)

    def test_raw_is_bounded_stable_and_refuses_symlinks(self):
        with TemporaryDirectory() as t:
            p=Path(t)/'doc';p.write_bytes(b'{"a":1}')
            self.assertEqual(c.read(p),{'a':1})
            with self.assertRaises(ValueError):c.raw(p,2)
            q=Path(t)/'link';q.symlink_to(p)
            with self.assertRaises(OSError):c.raw(q)
            for data in (b'{"x":NaN}',b'{"x":1e9999}'):
                p.write_bytes(data)
                with self.assertRaises(ValueError):c.read(p)

    def test_exclusive_publication_does_not_replace_existing_evidence(self):
        with TemporaryDirectory() as t:
            p=Path(t)/'record.json';ref=c.publish(p,dict(accepted=False))
            self.assertEqual(ref['sha256'],hashlib.sha256(p.read_bytes()).hexdigest())
            with self.assertRaises(FileExistsError):c.publish(p,dict(accepted=True))
            self.assertFalse(c.read(p)['accepted'])

    def test_stage_native_arguments_select_parent_only_for_owning_migration(self):
        plan=dict(parent_inputs=dict(path='/OLD',sha256='1'*64),inputs=dict(path='/NEW',sha256='2'*64))
        for stage in ('migration','preflight','run'):
            s=dict(stage=stage,run_dir='/out',restart_checkpoint=dict(path='/cp',sha256='3'*64))
            args=c.native_args(s,plan)
            self.assertEqual(args[args.index('--inputs')+1],'/OLD' if stage=='migration' else '/NEW')
            self.assertEqual('--checkpoint-only' in args,stage!='run')
            self.assertNotIn('--migration',args)

    def test_append_run_denies_every_prefix_replay_and_checkpoint_only_transport(self):
        class Base:
            def __init__(self):pass
            def water(self,event_id):return event_id
        for stage in ('migration','preflight','run'):
            cls=worker.run_type(Base,c,{},'a'*64,stage,None,None);run=cls()
            run.append_prepared=True;run.next_event_index=3;run.accepted=[dict(event_id=n) for n in c.PREFIX]
            for event in ('water_1','wind_1','wind_2'):
                with self.assertRaises(ValueError):run.water(event)
            with self.assertRaises(ValueError):run.wind_event('wind_2')
            if stage=='run':self.assertEqual(run.water('water_2'),'water_2')
            else:
                with self.assertRaises(ValueError):run.water('water_2')
            run.append_prepared=False
            with self.assertRaises(ValueError):run.water('water_2')

    def test_stage_scope_refuses_nonterminal_prefix_or_unknown_identity(self):
        plan=dict(parent_time_s_hex=(1.).hex(),parent_checkpoint=dict(path='/cp',sha256='0'*64))
        identity=dict(source_lock_sha256=c.OLD_LOCK,profile=c.OLD_PROFILE,input_manifest_sha256=c.OLD_INPUT)
        envelope=dict(identity=identity,next_event_index=3,state=dict(accepted=[dict(event_id=n) for n in c.PREFIX]),
            head=dict(role='boundary',time_s_hex=(1.).hex()),epoch=dict(kind='original',prefix_accounting_complete=True))
        spec=dict(schema='masy.append_water2_stage.v1',stage='migration',entrypoint=c.ENTRY,
            run_dir=str(c.TASK/'migration_01_LOCAL_ONLY'),plan=dict(path=str(c.TASK/'controller_plan_LOCAL_ONLY.json'),sha256='a'*64),
            restart_checkpoint=plan['parent_checkpoint'],transition_proof=None,cold_proof=None)
        def read(path,expected=None):return copy.deepcopy(spec if path=='/spec' else envelope)
        with patch.object(c,'read',side_effect=read),patch.object(c,'sha',return_value='a'*64):
            self.assertEqual(c.stage_spec('/spec','b'*64,plan,'migration'),spec)
            for key,value in [('next_event_index',2),('head',dict(role='active',time_s_hex=(1.).hex())),
                    ('epoch',dict(kind='suffix',prefix_accounting_complete=False))]:
                original=envelope[key];envelope[key]=value
                with self.assertRaises(ValueError):c.stage_spec('/spec','b'*64,plan,'migration')
                envelope[key]=original
            envelope['identity']['source_lock_sha256']='f'*64
            with self.assertRaises(ValueError):c.stage_spec('/spec','b'*64,plan,'migration')

    def test_exit_receipt_before_original_parent_reaping_keeps_waiting(self):
        def exists(path):return path.name=='guard_exit_LOCAL_ONLY.json'
        with patch.object(predecessor.Path,'exists',exists),patch.object(predecessor,'present',return_value=True), \
                patch.object(predecessor,'verify_complete') as verify:
            status,_=predecessor.observe()
            self.assertEqual(status,'exiting');verify.assert_not_called()
        with patch.object(predecessor.Path,'exists',exists),patch.object(predecessor,'present',return_value=False), \
                patch.object(predecessor,'verify_complete',return_value={'fixture_only':True}) as verify:
            self.assertEqual(predecessor.observe(),('complete_verified',{'fixture_only':True}))
            verify.assert_called_once()

    def test_owner_exit_race_and_recoverable_pause_do_not_cancel_append(self):
        doc=dict(supervisor=dict(pid=predecessor.GUARD[0],start_ticks=predecessor.GUARD[1]),
            model=dict(pid=predecessor.MODEL[0],start_ticks=predecessor.MODEL[1]),utc='FIXTURE',
            pause=dict(reason='device_monitor_unavailable',auto_resume=True,additional_reasons=[]),
            hold_error=None,violations=[],errors=[],event_clock=dict(current_event_id='water_1'))
        with patch.object(predecessor.Path,'exists',return_value=False), \
                patch.object(predecessor,'document',return_value=doc),patch.object(predecessor,'present',return_value=True):
            self.assertEqual(predecessor.observe()[0],'recoverable_pause')
            doc['pause']['additional_reasons']=['not_recoverable']
            self.assertEqual(predecessor.observe()[0],'guard_hold')
        calls=[]
        def exists(path):
            if path.name=='guard_exit_LOCAL_ONLY.json':calls.append(True);return len(calls)>1
            return False
        with patch.object(predecessor.Path,'exists',exists),patch.object(predecessor,'document',return_value=doc), \
                patch.object(predecessor,'present',return_value=False):
            self.assertEqual(predecessor.observe()[0],'exiting')

    def test_monitor_retries_bad_live_read_and_retains_parent_past_216hours(self):
        from unittest.mock import Mock
        guard=Mock();guard.poll.side_effect=[None,None,0];guard.wait.return_value=0
        identity=dict(pid=123,start_ticks='4')
        live=dict(supervisor=identity,pause=None,errors=[],violations=[])
        with patch.object(controller.Path,'exists',return_value=True), \
                patch.object(controller,'read',side_effect=[ValueError('replacement race'),live,live]), \
                patch.object(controller,'publish') as publish,patch.object(controller,'notice') as notice, \
                patch.object(controller,'heartbeat'),patch.object(controller.time,'sleep'), \
                patch.object(controller.time,'monotonic',side_effect=[0,1,1,216*3600+1,216*3600+2]):
            controller.monitor(guard,identity,{},{} )
        guard.wait.assert_called_once()
        self.assertTrue(any(call.args[0]=='long_guard_watch' for call in notice.call_args_list))
        receipt=publish.call_args.args[1]
        self.assertTrue(receipt['reaped']);self.assertEqual(receipt['method'],'controller_original_popen_wait')

    def test_idle_query_retries_and_requires_two_actual_healthy_reads(self):
        import subprocess
        row=c.UUID+', 0, 0\n'
        with patch.object(controller.subprocess,'check_output',side_effect=[subprocess.TimeoutExpired('smi',15),row,row]) as query, \
                patch.object(controller.shutil,'disk_usage',return_value=SimpleNamespace(free=40<<30)), \
                patch.object(controller,'heartbeat'),patch.object(controller,'notice'),patch.object(controller.time,'sleep'):
            result=controller.idle({})
        self.assertEqual(query.call_count,3);self.assertEqual(result[0],c.UUID)

    def test_checkpoint_only_helper_reaps_real_cpu_child_after_birth_metadata_error(self):
        # The explicit replacement child only sleeps; it imports no model and
        # never counts as native/GPU/physical restart evidence.
        import subprocess
        real_popen=subprocess.Popen;children=[]
        def spawn(_command,**kw):
            child=real_popen([sys.executable,'-I','-B','-c','import time;time.sleep(60)'],**kw)
            children.append(child);return child
        with TemporaryDirectory() as t,patch.object(controller,'TASK',Path(t)), \
                patch.object(controller.subprocess,'Popen',side_effect=spawn), \
                patch.object(controller,'birth',side_effect=OSError('metadata read fixture')):
            with self.assertRaisesRegex(OSError,'metadata read fixture'):
                controller.checkpoint_stage('migration',dict(path='/spec',sha256='a'*64),{})
        self.assertEqual(len(children),1);self.assertIsNotNone(children[0].returncode)

    def test_startup_codec_matches_actual_locked_origin_and_refuses_other_path(self):
        from masy import paired_restart
        root=Path(paired_restart.__file__).resolve().parents[3]
        cfg=dict(lock=dict(path='/lock',sha256='a'*64))
        with patch.object(controller,'read',return_value=dict(objects=dict(masy=dict(path=str(root))))):
            self.assertIs(controller.check_codec(cfg),paired_restart)
        with patch.object(controller,'read',return_value=dict(objects=dict(masy=dict(path='/tmp/wrong-source')))):
            with self.assertRaises(ValueError):controller.check_codec(cfg)

    def test_notification_helper_is_reaped_on_birth_metadata_failure(self):
        import subprocess
        real_popen=subprocess.Popen;children=[]
        def spawn(_command,**kw):
            child=real_popen([sys.executable,'-I','-B','-c','import time;time.sleep(60)'],**kw)
            children.append(child);return child
        with TemporaryDirectory() as t,patch.object(controller,'TASK',Path(t)), \
                patch.object(controller.subprocess,'Popen',side_effect=spawn), \
                patch.object(controller,'birth',side_effect=OSError('notice metadata fixture')):
            with self.assertRaisesRegex(OSError,'notice metadata fixture'):
                controller.notification('fixture_only',{},dict(codex='/unused',thread_id='fixture',
                    notification_environment=dict(PATH='/usr/bin:/bin')))
        self.assertEqual(len(children),1);self.assertIsNotNone(children[0].returncode)

    def test_notification_child_uses_explicit_environment_without_model_home(self):
        from unittest.mock import Mock
        child=Mock(pid=123);child.wait.return_value=0;child.poll.return_value=0
        env=dict(HOME='/home/okin',PATH='/usr/bin:/bin')
        with TemporaryDirectory() as t,patch.object(controller,'TASK',Path(t)), \
                patch.object(controller.subprocess,'Popen',return_value=child) as spawn, \
                patch.object(controller,'birth',return_value=dict(pid=123,start_ticks='4')):
            controller.notification('fixture_env',{},dict(codex='/unused',thread_id='fixture',notification_environment=env))
        self.assertEqual(spawn.call_args.kwargs['env'],env)


if __name__=='__main__':unittest.main()
