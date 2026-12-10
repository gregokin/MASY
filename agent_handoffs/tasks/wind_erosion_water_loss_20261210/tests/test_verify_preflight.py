"""Fail-closed qualification proof gates; no model or GPU execution."""
from pathlib import Path
import importlib.util
import json
import tempfile
import unittest
from unittest.mock import patch

SOURCE = Path(__file__).resolve().parents[1]/'verify_preflight.py'
SPEC = importlib.util.spec_from_file_location('water_loss_preflight_gates',SOURCE)
v = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(v)


class VerificationGates(unittest.TestCase):
    def test_tampered_lock_refuses_before_project_import(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            (root/'runtime_01_LOCAL_ONLY').mkdir()
            path=root/'untrusted_lock.json'
            path.write_text(json.dumps(dict(sys_path_prefix=['/tmp/untrusted_source'])))
            (root/'runtime_01_LOCAL_ONLY/prepared.json').write_text(json.dumps(dict(
                lock=dict(path=str(path),sha256='a'*64))))
            with patch.object(v,'T',root), patch.object(v.importlib.util,'spec_from_file_location',
                    side_effect=AssertionError('project imports must not be reached')) as imports:
                with self.assertRaisesRegex(RuntimeError,'external SHA256'):
                    v.main()
            imports.assert_not_called()

    def test_only_normally_closed_zero_exit_and_real_wait_qualify(self):
        good=dict(status='closed',exit_code=0,reaped=True,termination_reason=None)
        v.require_closed_launch(good)
        for update in (dict(status='running'),dict(exit_code=False),dict(exit_code=1),
                       dict(reaped=False),dict(termination_reason='native_check_wall_limit'),
                       dict(termination_reason='native_check_cancelled')):
            with self.subTest(update=update),self.assertRaises(RuntimeError):
                v.require_closed_launch(dict(good,**update))
        del good['termination_reason']
        with self.assertRaises(RuntimeError):v.require_closed_launch(good)


if __name__ == '__main__':
    unittest.main()
