"""Metadata refusal tests only; fixtures are not physical completion evidence."""
from pathlib import Path
from fractions import Fraction
import copy
import importlib.util
import tempfile
import unittest

spec = importlib.util.spec_from_file_location('append_predecessor_under_test', Path(__file__).with_name('predecessor.py'))
p = importlib.util.module_from_spec(spec)
spec.loader.exec_module(p)


def fixtures():
    guard = dict(schema='masy.per_event_supervision.exit.v1', success=True, complete=True,
        physical_completion_claimed=True, sources_unchanged_at_exit=True, ownership_assumed=True,
        model_exit_code=0, reaping=dict(verified=True,method='supervisor_popen_wait',
            model_process_absent_after=True,exit_code=0), violations=[],errors=[],
        hold_error=False,held_at_exit=False,pause=None,
        native_result=dict(complete=True,physical_complete=True),
        policy=dict(p.LIMITS,event_ids=['water_1','wind_2'],fixture=False),
        supervisor=dict(pid=p.GUARD[0],start_ticks=p.GUARD[1],config_sha256=p.GUARD_SHA),
        model=dict(pid=p.MODEL[0],start_ticks=p.MODEL[1]),run_dir=str(p.RUN),gpu_uuid=p.UUID,mode='spawn')
    native = dict(complete=True,physical_complete=True,movie_history_complete=True,plants=False,
        accepted_events=[dict(event_id=e,event_type=t) for e,t in zip(p.EVENTS,['wind','water','wind'])],
        input_manifest_sha256=p.INPUT_SHA,source_lock=dict(lock_sha256=p.LOCK_SHA),
        sediment_budget=dict(residual_by_class_kg=[0.],summed_native_bound_kg=1e-8,
            epoch_start_s_hex=(0.).hex(),covers_full_prefix=True,closes_within_native_bounds=True),
        prefix_accounting_complete=True,profile=p.PROFILE,scenario_kind='wind',
        completion_policy_revision=dict(max_excess_depth_m=1e-4,mean_excess_depth_m=1e-4/300,
            controller_plan_sha256=p.PLAN_SHA))
    waited=dict(pid=p.MODEL[0],start_ticks=p.MODEL[1],reaped=True,exit_code=0)
    return guard,native,waited


class PredecessorRefusals(unittest.TestCase):
    def test_correct_metadata_shape_only(self):
        self.assertEqual(p.completion_problems(*fixtures()),[])

    def test_no_success_from_native_result_without_original_wait(self):
        for key,value in [('reaped',False),('exit_code',1),('exit_code',False),('pid',1234)]:
            guard,native,waited=fixtures();waited[key]=value
            with self.subTest(key=key,value=value):
                self.assertTrue(p.completion_problems(guard,native,waited))

    def test_no_success_from_hold_error_or_changed_policy(self):
        for key,value in [('pause',{'reason':'limit'}),('errors',['monitor failed']),
                          ('model_exit_code',False),('physical_completion_claimed',False)]:
            guard,native,waited=fixtures();guard[key]=value
            with self.subTest(key=key):self.assertTrue(p.completion_problems(guard,native,waited))
        guard,native,waited=fixtures();guard['policy']['event_wall_s']=1
        self.assertTrue(p.completion_problems(guard,native,waited))

    def test_exact_owner_and_reaping_method_required(self):
        guard,native,waited=fixtures();guard['supervisor']['start_ticks']='1'
        self.assertTrue(p.completion_problems(guard,native,waited))
        guard,native,waited=fixtures();guard['reaping']['method']='observer_guess'
        self.assertTrue(p.completion_problems(guard,native,waited))

    def test_no_three_event_completion_claim_with_water2_replayed(self):
        guard,native,waited=fixtures()
        native['accepted_events'].append(dict(event_id='water_2',event_type='water'))
        self.assertTrue(p.completion_problems(guard,native,waited))

    def test_original_100um_policy_source_and_input_are_required(self):
        for target,key,value in [('completion_policy_revision','max_excess_depth_m',2e-4),
                                 ('source_lock','lock_sha256','0'*64)]:
            guard,native,waited=fixtures();native[target][key]=value
            with self.subTest(target=target):self.assertTrue(p.completion_problems(guard,native,waited))
        guard,native,waited=fixtures();native['input_manifest_sha256']='0'*64
        self.assertTrue(p.completion_problems(guard,native,waited))

    def test_physical_completion_and_conservation_are_required(self):
        for key,value in [('complete',False),('physical_complete',False),('verification_failure','source error')]:
            guard,native,waited=fixtures();native[key]=value
            with self.subTest(key=key):self.assertTrue(p.completion_problems(guard,native,waited))
        guard,native,waited=fixtures();native['sediment_budget']['residual_by_class_kg']=[1.]
        self.assertTrue(p.completion_problems(guard,native,waited))

    def test_evidence_reads_refuse_symlinks_and_byte_cap(self):
        with tempfile.TemporaryDirectory(dir=p.TASK) as name:
            root=Path(name);file=root/'receipt';file.write_bytes(b'abc')
            link=root/'link';link.symlink_to(file)
            with self.assertRaises(OSError):p.raw(link)
            with self.assertRaises(ValueError):p.raw(file,cap=2)
            self.assertEqual(p.raw(file,cap=3),b'abc')


def occurrence(kind, start, end, role, event_id='water_1'):
    return dict(kind=kind, event_id=event_id, role_after=role, clocks=dict(
        start_s_hex=float(start).hex(), end_s_hex=float(end).hex(),
        realized_elapsed_s=str(Fraction(float(end))-Fraction(float(start)))))


class OccurrenceChainRefusals(unittest.TestCase):
    def chain(self):
        return [occurrence('storm',7200,7800,'pending_recession'),
                occurrence('recession',7800,7801,'boundary')]

    def check(self, rows, end=7801):
        p.verify_occurrence_chain(rows, float(7200).hex(), float(end).hex())

    def test_real_followup_shape_is_accepted(self):
        self.check(self.chain())

    def test_single_complete_storm_remains_accepted(self):
        self.check([occurrence('storm',7200,7800,'boundary')],7800)

    def test_multiple_pending_recessions_require_one_final_boundary(self):
        self.check([occurrence('storm',7200,7800,'pending_recession'),
                    occurrence('recession',7800,7800.5,'pending_recession'),
                    occurrence('recession',7800.5,7801,'boundary')])

    def test_pending_storm_alone_never_means_complete(self):
        with self.assertRaises(ValueError): self.check(self.chain()[:1],7800)

    def test_missing_or_extra_boundary_is_refused(self):
        for index, role in [(0,'boundary'),(0,'unknown'),(1,'pending_recession'),(1,'active')]:
            rows=self.chain(); rows[index]['role_after']=role
            with self.subTest(index=index,role=role), self.assertRaises(ValueError): self.check(rows)

    def test_wrong_event_or_duplicate_storm_is_refused(self):
        for index,key,value in [(0,'event_id','water_2'),(1,'event_id','water_2'),
                                (0,'kind','recession'),(1,'kind','storm'),(1,'kind','wind')]:
            rows=self.chain();rows[index][key]=value
            with self.subTest(index=index,key=key,value=value), self.assertRaises(ValueError): self.check(rows)

    def test_gap_overlap_and_time_reversal_are_refused(self):
        for start,end in [(7800.25,7801),(7799.75,7801),(7800,7799)]:
            rows=self.chain();rows[1]=occurrence('recession',start,end,'boundary')
            with self.subTest(start=start,end=end), self.assertRaises(ValueError): self.check(rows)

    def test_wrong_realized_elapsed_or_final_event_clock_is_refused(self):
        rows=self.chain();rows[1]['clocks']['realized_elapsed_s']='2/1'
        with self.assertRaises(ValueError):self.check(rows)
        with self.assertRaises(ValueError):self.check(self.chain(),7802)

    def test_missing_chain_or_initial_interval_is_refused(self):
        with self.assertRaises(ValueError):self.check([])
        with self.assertRaises(ValueError):self.check(None)
        rows=self.chain();rows[0]=occurrence('storm',7201,7800,'pending_recession')
        with self.assertRaises(ValueError):self.check(rows)


if __name__=='__main__':
    unittest.main()
