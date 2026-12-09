"""Regressions for the reviewed startup recovery and final native-error cases."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch
import test_spawn_guard as fixtures
gmod, s = fixtures.gmod, fixtures.s


class StartupTests(unittest.TestCase):
    def test_initial_unresolved_clock_or_error_becomes_explicit_sticky_hold(self):
        for cause in ('unresolved', 'error'):
            with self.subTest(cause=cause), tempfile.TemporaryDirectory() as temp:
                g = fixtures.RecoveryGateTests().guard(Path(temp))
                if cause == 'unresolved':
                    g.clock.resolved = False
                else:
                    g.errors.append(dict(kind='fixture_journal_error'))
                with patch.object(s.Supervisor, '_owner_guards'):
                    g._owner_guards(None)
                g._pause_model.assert_any_call('monitor_recovery_blocked',
                    'supervisor errors or initial accepted event clock unresolved; explicit non-auto hold')
                g._signal.assert_not_called()
                g.clock.resume.assert_not_called()

    def test_failure_at_natural_exit_is_a_violation_before_vendor_finalization(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp);(root/'model').mkdir();(root/'model/failure.json').write_text('{}')
            g = fixtures.RecoveryGateTests().guard(root);g._violation = Mock()
            with patch.object(s.Supervisor, '_finalize', return_value='fixture-finalized') as final:
                self.assertEqual(g._finalize('model_exited', exit_code=0), 'fixture-finalized')
            g._violation.assert_called_once_with('native_failure_record_present', 'native failure present at process exit')
            final.assert_called_once_with('model_exited', exit_code=0)


if __name__ == '__main__':
    unittest.main()
