"""Metadata-only refusal checks for this experiment's launch scope."""
from pathlib import Path
import hashlib
import tempfile
import unittest
from unittest.mock import patch
import test_spawn_guard as fixtures

g = fixtures.gmod


class ScopeTests(unittest.TestCase):
    def document(self, root):
        for name in ('launch_bound_case.py', 'source_acceptance.json', 'control_acceptance.json',
                     'full_preflight_verification_LOCAL_ONLY.json',
                     'short_restart_verification_LOCAL_ONLY.json', 'scenario_spec_LOCAL_ONLY.json'):
            (root/name).write_text('CPU FIXTURE ONLY\n')
        paths = [Path(g.__file__), g.BASE, g.v.RECOVERY, g.v.r.BASE,
                 *(root/n for n in ('launch_bound_case.py', 'source_acceptance.json', 'control_acceptance.json',
                    'full_preflight_verification_LOCAL_ONLY.json', 'short_restart_verification_LOCAL_ONLY.json',
                    'scenario_spec_LOCAL_ONLY.json'))]
        expected = {str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
        spec = root/'scenario_spec_LOCAL_ONLY.json'
        return dict(schema=g.s.SCHEMA_CONFIG, mode='spawn', run_dir=str(root/'full_wtw_01_LOCAL_ONLY'),
            event_ids=list(g.EVENTS), **g.POLICY, gpu_uuid=g.UUID, expected_sha256=expected,
            expected_model_entry=g.ENTRY, state_path=str(root/'guard_state_LOCAL_ONLY.json'),
            exit_path=str(root/'guard_exit_LOCAL_ONLY.json'), environment=dict(g.ENVIRONMENT),
            command=['/home/okin/MAPLE/.venv/bin/python', '-B', str(root/'launch_bound_case.py'),
                '--spec', str(spec), '--spec-sha256', expected[str(spec)], '--run-dir', '{run}',
                '--entrypoint', g.ENTRY])

    def test_exact_three_event_scope_passes_without_spawn(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp).resolve()
            with patch.object(g, 'TASK', root):
                c = g.validate_config(self.document(root), root/'guard_config_LOCAL_ONLY.json', 'a'*64)
            self.assertEqual(c.event_ids, ('wind_1', 'water_1', 'wind_2'))
            self.assertEqual(c.event_wall_s, 144000)
            self.assertEqual(g.s.EVENT_IDS, g.EVENTS)

    def test_fourth_event_wrong_device_caps_environment_or_missing_pin_refuse(self):
        for cause in ('fourth', 'device', 'budget', 'environment', 'pin'):
            with self.subTest(cause=cause), tempfile.TemporaryDirectory() as temp:
                root = Path(temp).resolve()
                doc = self.document(root)
                if cause == 'fourth': doc['event_ids'].append('water_2')
                if cause == 'device': doc['gpu_uuid'] = 'GPU-UNAUTHORIZED'
                if cause == 'budget': doc['event_wall_s'] += 1
                if cause == 'environment': doc['environment']['CUDA_VISIBLE_DEVICES'] = '1'
                if cause == 'pin': del doc['expected_sha256'][str(root/'source_acceptance.json')]
                with patch.object(g, 'TASK', root), self.assertRaises(g.s.Refusal):
                    g.validate_config(doc, root/'guard_config_LOCAL_ONLY.json', 'a'*64)


if __name__ == '__main__':
    unittest.main()
