"""Synthetic metadata checks: no arrays, native model imports, GPUs or signals."""
from pathlib import Path
from fractions import Fraction
import copy
import importlib.util
import sys
import unittest
from unittest.mock import patch

CONTROL = Path(__file__).resolve().parents[1] / 'control'
sys.path.insert(0, str(CONTROL))
import predecessor as p
import case_adapter as c


def fixture():
    events, prior = [], 0.0
    for eid, duration in zip(p.EVENTS, (7200., 601., 7200., 601.)):
        end = prior + duration
        events.append(dict(event_id=eid, event_type='wind' if eid.startswith('wind') else 'water',
            clocks=dict(start_s=prior, end_s=end, start_s_hex=prior.hex(), end_s_hex=end.hex(),
                realized_elapsed_s=str(Fraction(end) - Fraction(prior)))))
        prior = end
    waters = []
    for event, export in zip((events[1], events[3]), (.25, .5)):
        clocks = event['clocks']
        waters.append(dict(event_id=event['event_id'], kind='storm', role_after='boundary', clocks=clocks,
            rain_end_s_hex=(clocks['start_s'] + 600.).hex(), sediment_export_by_class_kg=[export],
            native_audit=dict(quiet=dict(ready=True),
                water=dict(closes=True, global_residual_m3=0., global_bound_m3=1.,
                    max_cell_residual_m3=0., cell_bound_m3=1.),
                sediment=dict(closes=True, class_closure_residual_kg=[0.], class_closure_bound_kg=1., mobile_kg=[0.]))))
    native = dict(complete=True, physical_complete=True, movie_history_complete=True,
        accepted_events=events, source_lock=dict(lock_sha256=p.LOCK_SHA),
        input_manifest_sha256=p.INPUT_SHA, sediment_budget=dict(closes_within_native_bounds=True,
            residual_by_class_kg=[0.], summed_native_bound_kg=1., epoch_start_s_hex=0.0.hex(), covers_full_prefix=True),
        prefix_accounting_complete=True, profile='masy.paired_terrain_runner.current_20261203.cuda.v1',
        scenario_kind='wind', initial_full_holder_digest=dict(sha256=p.HOLDER_SHA), plants=False,
        water_reset=False, water=dict(occurrences=waters,
            cumulative=dict(sediment_export_by_class_kg_exact=['3/4'], sediment_export_by_class_kg=[.75]),
            native_lifecycle_ledger=dict(residual_m3=0., residual_bound_m3=1.)))
    guard = dict(schema='masy.per_event_supervision.exit.v1', success=True, complete=True,
        physical_completion_claimed=True, sources_unchanged_at_exit=True, ownership_assumed=True,
        model_exit_code=0, violations=[], errors=[], hold_error=False, held_at_exit=False, pause=None,
        native_result=dict(complete=True, physical_complete=True, movie_history_complete=True),
        policy=dict(**p.LIMITS, event_ids=p.EVENTS, fixture=False, telemetry_recovery=p.POLICY),
        supervisor=dict(pid=p.GUARD[0], start_ticks=p.GUARD[1], config_sha256=p.GUARD_SHA),
        old_source_receipt=dict(launch_sha256='exit'),
        model=dict(pid=p.MODEL[0], start_ticks=p.MODEL[1]), run_dir=str(p.RUN), gpu_uuid=p.UUID, mode='attach',
        reaping=dict(verified=True, method='original_parent_wait', original_popen_verified=True,
            original_reaped=True, model_process_absent_after=True, original_exit_code=0,
            real_parent_pid=p.PARENT[0], real_parent_start_ticks=p.PARENT[1], original_exit_receipt_sha256='exit'),
        event_clock=dict(accepted_prefix=p.EVENTS, resolved=True, expired=False, paused=False, flags=[],
            frozen_at_process_exit=True, finalization_charged_to_last_event=True, elapsed_active_s=4.,
            completed=[dict(event_id=e, active_wall_s=1.) for e in p.EVENTS]),
        resources=dict(peak_rss_bytes=1, peak_driver_device_bytes=1, cpu=dict(used_s=1.), logs=dict(stdout=0, stderr=0)))
    launch = dict(pid=p.MODEL[0], start_ticks=p.MODEL[1], physical_uuid=p.UUID,
        config_sha256='9f7bd3673f97d6b52b833637ba7d2c730022450dc71ddd44fa5db8df56b54650')
    original = dict(pid=p.MODEL[0], start_ticks=p.MODEL[1], reaped=True, exit_code=0,
        termination_reason='device_monitor_unavailable')  # historical reason is not model failure
    return {p.CASE/'guard_exit_LOCAL_ONLY.json':guard, p.RUN/'model/result.json':native,
        p.RUN/'launch.json':launch, p.RUN/'exit.json':original,
        p.CASE/'prepare01_LOCAL_ONLY/config_LOCAL_ONLY.json':dict(expected_sha256={})}


class PredecessorTests(unittest.TestCase):
    def verify(self, data=None, birth_present=False):
        data = fixture() if data is None else data
        with patch.object(p, 'document', side_effect=lambda path:data[Path(path)]), \
             patch.object(p, 'sha', side_effect=lambda path:p.GUARD_SHA if str(path).endswith('config_LOCAL_ONLY.json') else 'exit'), \
             patch.object(p, 'present', return_value=birth_present):
            return p.verify()

    def test_complete_real_parent_and_exact_occurrence_sum(self):
        self.assertEqual(self.verify()['total_water_sediment_export_kg'], .75)

    def test_guard_and_native_success_are_independently_required(self):
        for kind, field, value in [('g','success',False), ('g','errors',['error']),
                                  ('n','physical_complete',False), ('n','movie_history_complete',False)]:
            d=fixture(); d[p.CASE/'guard_exit_LOCAL_ONLY.json' if kind=='g' else p.RUN/'model/result.json'][field]=value
            with self.subTest(kind=kind,field=field),self.assertRaises(ValueError):self.verify(d)

    def test_actual_birth_or_zombie_prevents_successor(self):
        with self.assertRaises(ValueError):self.verify(birth_present=True)

    def test_wait_receipt_and_exact_original_parent_are_required(self):
        for field,value in [('original_popen_verified',False),('original_reaped',False),
                            ('original_exit_code',1),('real_parent_pid',999)]:
            d=fixture();d[p.CASE/'guard_exit_LOCAL_ONLY.json']['reaping'][field]=value
            with self.subTest(field=field),self.assertRaises(ValueError):self.verify(d)
        d=fixture();d[p.RUN/'exit.json']['reaped']=False
        with self.assertRaises(ValueError):self.verify(d)

    def test_resource_or_prior_event_overrun_is_rejected(self):
        d=fixture();d[p.CASE/'guard_exit_LOCAL_ONLY.json']['resources']['peak_rss_bytes']=p.LIMITS['rss_limit_bytes']+1
        with self.assertRaises(ValueError):self.verify(d)
        d=fixture();d[p.CASE/'guard_exit_LOCAL_ONLY.json']['event_clock']['completed'][0]['active_wall_s']=144001
        with self.assertRaises(ValueError):self.verify(d)

    def test_unfinished_rain_water_mobile_load_and_budget_are_rejected(self):
        for group,field,value in [('quiet','ready',False),('water','closes',False),
                                  ('water','global_residual_m3',2.),('sediment','mobile_kg',[.1])]:
            d=fixture();d[p.RUN/'model/result.json']['water']['occurrences'][1]['native_audit'][group][field]=value
            with self.subTest(field=field),self.assertRaises(ValueError):self.verify(d)
        d=fixture();d[p.RUN/'model/result.json']['water']['occurrences'][1]['rain_end_s_hex']=99999.0.hex()
        with self.assertRaises(ValueError):self.verify(d)

    def test_clock_gap_or_export_replay_is_rejected(self):
        d=fixture();d[p.RUN/'model/result.json']['accepted_events'][1]['clocks']['start_s_hex']=1.0.hex()
        with self.assertRaises(ValueError):self.verify(d)
        d=fixture();d[p.RUN/'model/result.json']['water']['cumulative']['sediment_export_by_class_kg_exact']=['1/1']
        with self.assertRaises(ValueError):self.verify(d)


class AdapterTests(unittest.TestCase):
    def test_wrong_spec_or_mode_refuses_before_bootstrap(self):
        for argv in [[],['--mode','production','--spec','/wrong','--spec-sha256',c.SPEC_SHA],
            ['--mode','checkpoint','--spec',str(c.SPEC),'--spec-sha256',c.SPEC_SHA]]:
            with patch.object(p,'verify') as v,patch.object(p,'pinned') as loader:
                with self.assertRaises((ValueError,SystemExit)):c.main(argv)
                v.assert_not_called();loader.assert_not_called()


if __name__ == '__main__':
    unittest.main()
