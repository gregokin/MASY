"""Synthetic CPU-only movie-metadata refusal checks; no media/model reads."""
from pathlib import Path
import copy
import importlib.util
import unittest

SPEC = importlib.util.spec_from_file_location("null_movie_media_verifier", Path(__file__).with_name("verify_media.py"))
v = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(v)


class ExactTimingTests(unittest.TestCase):
    def fixture(self, frames=220, fps="44/3", duration="15/1", duration_ts=230400, time_base="1/15360"):
        return dict(frames=frames, fps_rational=fps, duration_s_exact=duration), dict(
            codec_name="h264", pix_fmt="yuv420p", width=1320, height=720, nb_frames=str(frames),
            avg_frame_rate=fps, duration_ts=duration_ts, time_base=time_base)

    def test_exact_all_state_and_uniform_15s_tick_durations(self):
        receipt, meta = self.fixture()
        v.check_metadata(receipt, meta)
        receipt, meta = self.fixture(frames=450, fps="30/1")
        v.check_metadata(receipt, meta)
        receipt, meta = self.fixture(fps="6/1", duration="110/3", duration_ts=563200)
        v.check_metadata(receipt, meta)

    def test_dropped_frame_rate_tick_or_codec_change_refused(self):
        for key, value in (("nb_frames", "219"), ("avg_frame_rate", "15/1"),
                ("duration_ts", 230399), ("time_base", "1/15361"),
                ("codec_name", "hevc"), ("pix_fmt", "rgb24"), ("width", 0)):
            with self.subTest(key=key):
                receipt, meta = self.fixture()
                meta[key] = value
                with self.assertRaises(ValueError):
                    v.check_metadata(receipt, meta)


if __name__ == "__main__":
    unittest.main()
