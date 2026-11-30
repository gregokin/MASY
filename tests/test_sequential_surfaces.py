"""Sequence diagnostics retain native times, references and source identities."""
import hashlib
from pathlib import Path
import tempfile
import unittest

import numpy as np

from masy.daily_wind import DailyWindError
from masy.daily_wind_cuda import CudaWindExecutor
from masy.sequential_terrain_cuda import SequentialWindOccurrence
from masy.sequential_movies import SurfaceHistory, open_history


class SequentialSurfaceTests(unittest.TestCase):
    def test_streamed_reference_and_tamper_refusal(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / 'history'
            mask = np.array([[True, False], [True, True]])
            initial = np.array([[1401., -32767.], [1400., 1399.]])
            original = initial.copy()
            water = np.zeros_like(initial)
            h = SurfaceHistory(root, mask, .25)
            h.append(elevation_m=initial, water_depth_m=water,
                     metadata=dict(physical_time_s=0., phase='initial', event_id='initial'))
            initial[0, 0] -= .02
            water[1, 0] = .003
            h.append(elevation_m=initial, water_depth_m=water,
                     metadata=dict(physical_time_s=7200.125, phase='rain', event_id='water_1'))
            h.close()
            _, manifest, rows, loaded_mask, reference = open_history(root)
            np.testing.assert_array_equal(reference, original)
            np.testing.assert_array_equal(loaded_mask, mask)
            self.assertEqual(rows[-1]['physical_time_s_hex'], (7200.125).hex())
            self.assertFalse(manifest['diagnostics_are_restart'])
            self.assertFalse(manifest['interpolated'])
            frame = root / rows[-1]['file']
            raw = bytearray(frame.read_bytes()); raw[-1] ^= 1; frame.write_bytes(raw)
            with self.assertRaisesRegex(ValueError, 'identity'):
                open_history(root)

    def test_excluded_water_and_time_reversal_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            mask = np.array([[True, False]])
            z = np.array([[1., -32767.]])
            h = SurfaceHistory(Path(tmp) / 'h', mask, .25)
            with self.assertRaisesRegex(ValueError, 'outside'):
                h.append(elevation_m=z, water_depth_m=np.array([[0., .1]]),
                         metadata=dict(physical_time_s=0., phase='initial', event_id='initial'))
            h.append(elevation_m=z, water_depth_m=np.zeros_like(z),
                     metadata=dict(physical_time_s=1., phase='initial', event_id='initial'))
            with self.assertRaisesRegex(ValueError, 'nondecreasing'):
                h.append(elevation_m=z, water_depth_m=np.zeros_like(z),
                         metadata=dict(physical_time_s=0., phase='wind', event_id='wind_1'))
            self.assertEqual(h.count, 1)

    def test_full_declared_wind_has_no_calendar_and_daily_profile_stays_strict(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'wind.yaml'
            path.write_text('wind_forcing:\n  blocks:\n' + ''.join(
                f'  - shear_velocity_m_s: 0.8\n    direction_deg: {135 if i % 2 == 0 else 225}\n    duration_s: 300\n'
                for i in range(24)))
            w = SequentialWindOccurrence.read(path, index=0, occurrence_id='wind_1')
            repeated = SequentialWindOccurrence.read(path, index=2, occurrence_id='wind_2')
            self.assertEqual(w.declared_duration_s, 7200.)
            self.assertEqual(len(w.blocks), 24)
            self.assertEqual(w.sha256, hashlib.sha256(path.read_bytes()).hexdigest())
            self.assertNotEqual(w.occurrence_sha256, repeated.occurrence_sha256)
            self.assertNotIn('date', w.record())
            self.assertEqual([b.direction_deg for b in w.blocks[:4]], [135., 225., 135., 225.])
            with self.assertRaises(DailyWindError):
                CudaWindExecutor._check_occurrence(None, w)


if __name__ == '__main__':
    unittest.main()
