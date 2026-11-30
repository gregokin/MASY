"""The bare experiment cannot acquire dates, hidden rain or invented outlet slopes."""
from pathlib import Path
import tempfile
import unittest

import numpy as np

from masy.paired_terrain_runner import parse_sequence, fixed_exterior_outlets, PairedRunError
from masy.sequential_terrain_cuda import SequentialWindOccurrence


class PairedSequenceTests(unittest.TestCase):
    def sequence(self):
        return (b'# schema=masy.paired_bare_sequence.v1\n'
                b'# water_duration_s=600\n# water_intensity_mm_h=360\n'
                b'# event_chunk_s=1\n# max_event_calls=7200\n# max_recession_occurrences=16\n'
                b'# water_movie_interval_s=10\n# recession_movie_interval_s=60\n'
                b'event_id,event_type,event_file\nwind_1,wind,wind.yaml\nwater_1,water,\n'
                b'wind_2,wind,wind.yaml\nwater_2,water,\n')

    def test_forcing_reuse_and_controls_remain_in_sequence(self):
        p = parse_sequence(self.sequence(), 'wind')
        self.assertEqual([e['event_type'] for e in p['events']], ['wind', 'water', 'wind', 'water'])
        self.assertEqual(p['water_duration_s'] * p['water_intensity_mm_h'] / 3600., 60.)
        self.assertEqual(p['events'][0]['event_file'], p['events'][2]['event_file'])
        with self.assertRaises(PairedRunError):
            parse_sequence(self.sequence().replace(b'# event_chunk_s=1', b'# start_date=2026-01-01\n# event_chunk_s=1'), 'wind')
        with self.assertRaises(PairedRunError):
            parse_sequence(self.sequence().replace(b'# max_event_calls=7200', b'# max_event_calls=10'), 'wind')
        with self.assertRaises(PairedRunError):
            parse_sequence(self.sequence(), 'null')

    def test_local_continuation_leaves_hole_and_surface_untouched(self):
        row, col = np.mgrid[:5, :5]
        z = (100. - 2*col - row).astype(np.float64)
        mask = np.ones((5, 5), bool); mask[2, 2] = False
        z[2, 2] = -32767.
        before = z.copy()
        faces, exterior, receipt = fixed_exterior_outlets(z, mask)
        lookup = dict(zip(faces, exterior))
        self.assertEqual(lookup[(2, 1, 0, 1)], 94.)
        self.assertEqual(lookup[(1, 2, 1, 0)], 94.)
        self.assertNotIn((2, 3, 0, -1), lookup)
        self.assertEqual(len(faces), 12)
        self.assertEqual(receipt['faces_rounded_to_no_drop'], 0)
        np.testing.assert_array_equal(z, before)
        for (r, c, dr, dc), ext in lookup.items():
            self.assertTrue(mask[r, c])
            self.assertLess(ext, z[r, c])
            self.assertEqual(ext, 2*z[r, c] - z[r-dr, c-dc])

    def test_null_record_keeps_all_zero_shear_blocks(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'null.yaml'
            path.write_text('wind_forcing:\n  blocks:\n' + ''.join(
                f'  - shear_velocity_m_s: 0\n    direction_deg: {135 if i%2 == 0 else 225}\n    duration_s: 600\n'
                for i in range(12)))
            p = SequentialWindOccurrence.read(path, index=0, occurrence_id='wind_1')
            self.assertEqual(p.declared_duration_s, 7200.)
            self.assertEqual(len(p.blocks), 12)
            self.assertTrue(all(b.shear_velocity_m_s == 0 for b in p.blocks))


if __name__ == '__main__':
    unittest.main()
