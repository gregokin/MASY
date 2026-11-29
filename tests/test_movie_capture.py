"""Bounded diagnostics preserve arrays, native clocks and water sampling."""
import hashlib
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace as NS
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from masy.movie_capture import MovieHistory, MovieCaptureError, TerrainMovieObserver


def fields():
    return dict(elevation_m=np.arange(6, dtype=np.float64).reshape(2, 3),
                water_depth_m=np.full((2, 3), 0.002),
                soil_water_m=np.full((3, 2, 3), 0.01),
                biomass_kg_m2=np.ones((2, 3)))


def metadata(t, phase='initial'):
    return dict(physical_time_s=t, phase=phase, total_biomass_kg=6.,
                nominal_date='2030-06-01', event_id=None, event_elapsed_s=None,
                rain_end_elapsed_s=None, accepted_days=0, growth_updates=0)


class HistoryTests(unittest.TestCase):
    def test_recorded_states_and_hashes_round_trip_without_mutation(self):
        with tempfile.TemporaryDirectory() as tmp:
            mask = np.array([[1, 1, 0], [1, 1, 1]], dtype=bool)
            h = MovieHistory(Path(tmp)/'history', mask, .25, .25)
            values = fields()
            originals = {k: a.copy() for k, a in values.items()}
            h.append(**values, metadata=metadata(0.))
            # An instantaneous phase boundary can contain a distinct state.
            h.append(**values, metadata=metadata(0., 'wind_start'))
            h.append(**values, metadata=metadata(.5, 'wind_end'))
            receipt = h.close()
            manifest = json.loads((h.path/'manifest.json').read_text())
            self.assertTrue(manifest['complete'])
            self.assertEqual(receipt['frame_count'], 3)
            self.assertEqual(manifest['static_sha256'], hashlib.sha256((h.path/'static.npz').read_bytes()).hexdigest())
            self.assertEqual(manifest['index_sha256'], hashlib.sha256((h.path/'index.jsonl').read_bytes()).hexdigest())
            for i, line in enumerate((h.path/'index.jsonl').read_text().splitlines()):
                row = json.loads(line)
                file = h.path/row['file']
                self.assertEqual(row['index'], i)
                self.assertEqual(row['sha256'], hashlib.sha256(file.read_bytes()).hexdigest())
                self.assertEqual(row['bytes'], file.stat().st_size)
                self.assertEqual(float.fromhex(row['physical_time_s_hex']), row['physical_time_s'])
                with np.load(file, allow_pickle=False) as frame:
                    for name in values:
                        np.testing.assert_array_equal(frame[name], values[name])
            for name in values:
                np.testing.assert_array_equal(values[name], originals[name])
            np.testing.assert_array_equal(mask, h.mask)
            with self.assertRaises(MovieCaptureError):
                h.append(**values, metadata=metadata(1., 'final'))

    def test_refuse_rewound_time_and_frame_or_disk_budget(self):
        with tempfile.TemporaryDirectory() as tmp:
            h = MovieHistory(Path(tmp)/'history', np.ones((2, 3), bool), 1, 1, max_frames=2)
            h.append(**fields(), metadata=metadata(10.))
            with self.assertRaises(MovieCaptureError):
                h.append(**fields(), metadata=metadata(9., 'rain'))
            self.assertEqual(h.count, 1)
            h.append(**fields(), metadata=metadata(10., 'final'))
            with self.assertRaises(MovieCaptureError):
                h.append(**fields(), metadata=metadata(11., 'final'))
            disk = MovieHistory(Path(tmp)/'small', np.ones((2, 3), bool), 1, 1, max_total_bytes=1)
            with self.assertRaises(MovieCaptureError):
                disk.append(**fields(), metadata=metadata(0.))
            self.assertEqual(disk.count, 0)
            self.assertFalse((disk.path/'frame_000000.npz').exists())
            self.assertFalse(json.loads((disk.path/'manifest.json').read_text())['complete'])

    def test_bad_geometry_provenance_and_nonphysical_inventory_refuse(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'h'
            with self.assertRaises(MovieCaptureError):
                MovieHistory(path, np.ones((2, 3)), 1, 1)
            with self.assertRaises(MovieCaptureError):
                MovieHistory(path, np.ones((2, 3), bool), 1, 1, provenance={'complete': True})
            h = MovieHistory(Path(tmp)/'good', np.ones((2, 3), bool), 1, 1)
            with self.assertRaises(MovieCaptureError):
                h.append(**fields(), metadata=metadata(0., 'final'))
            values = fields()
            values['water_depth_m'][0, 0] = -1e-9
            with self.assertRaises(MovieCaptureError):
                h.append(**values, metadata=metadata(0.))
            self.assertEqual(h.count, 0)


class SamplingTests(unittest.TestCase):
    def test_sampling_never_advances_or_interpolates_native_time(self):
        observer = object.__new__(TerrainMovieObserver)
        observer.event_id = 0
        captured = []
        observer._capture = lambda session, phase, day, state, extra: captured.append((phase, None if state is None else state.t_s))
        session = object()
        state = lambda t, quiet=False: NS(t_s=t, quiet=NS(ready=quiet))
        observer(session, 'water_start', state=state(100.),
                 event=NS(schedule=NS(edges_s=np.array([100.,104.]), intensity_mm_per_h=np.array([1.]))))
        for t in (101., 102., 103., 104., 105., 113., 114.):
            observer(session, 'water_progress', state=state(t))
        observer(session, 'water_progress', state=state(114.5, True))
        observer(session, 'water_end')
        self.assertEqual(captured, [('water_start', 100.), ('rain', 102.), ('rain', 104.),
                                   ('recession', 114.), ('recession', 114.5), ('water_end', None)])
        self.assertIsNone(observer.event)
        self.assertIsNone(observer.event_origin)

    def test_zero_rain_and_repeated_quiet_do_not_invent_rain_or_flood_history(self):
        observer = object.__new__(TerrainMovieObserver)
        observer.event_id = 0
        captured = []
        observer._capture = lambda session, phase, day, state, extra: captured.append((phase, extra))
        state = lambda t, quiet=False: NS(t_s=t, quiet=NS(ready=quiet))
        observer(None, 'water_start', state=state(100.), extra=123,
                 event=NS(schedule=NS(edges_s=np.array([0.,1.]), intensity_mm_per_h=np.array([0.]))))
        self.assertIsNone(observer.rain_end_elapsed)
        for t in range(101,110):
            observer(None, 'water_progress', state=state(t, True))
        self.assertEqual(captured, [('water_start',123),('recession',123)])
        observer(None, 'water_progress', state=state(111., True))
        self.assertEqual(captured[-1], ('recession',123))
        self.assertEqual(len(captured),3)
        observer(None, 'water_progress', state=state(112., False))
        observer(None, 'water_progress', state=state(113., True))
        self.assertEqual(len(captured),4)


if __name__ == '__main__':
    unittest.main()
