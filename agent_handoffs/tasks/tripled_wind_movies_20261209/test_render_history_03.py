"""CPU-only recovery metadata tests with private synthetic media placeholders.

No native/GPU calls, actual model/output payloads or external process actions.
The prior Root media verification is synthetic here; no decode is claimed.
"""
from pathlib import Path
from fractions import Fraction
import contextlib
import copy
import importlib.util
import json
import tempfile
import unittest
from unittest.mock import patch

TASK = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("movie03_under_test", TASK / "render_history_03.py")
r = importlib.util.module_from_spec(spec); spec.loader.exec_module(r)
old_spec = importlib.util.spec_from_file_location("retained_movie02_cpu_tests", TASK / "test_render_history_02.py")
old = importlib.util.module_from_spec(old_spec); old_spec.loader.exec_module(old)
old.r = r


class NativeEvidenceTests(old.NativeEvidenceTests): pass
class ModelTimeTests(old.ModelTimeTests): pass
class LocalFieldValidationTests(old.LocalFieldValidationTests): pass


@contextlib.contextmanager
def recovery_fixture():
    with tempfile.TemporaryDirectory(prefix="movie03_cpu_metadata_") as temp:
        root = Path(temp); output = root / "movies"; output.mkdir()
        rows = [dict(physical_time_s_hex=float(t).hex()) for t in (0, 1, 2)]
        bounds = dict(elevation_m=[0, 2], delta_mm=[-1, 1], water_mm=[0, 3])
        receipts, reports = [], []
        for i, label in enumerate(r.OLD_LABELS):
            path = output / (r.PREFIX + label + ".mp4")
            path.write_bytes(("SYNTHETIC MEDIA PLACEHOLDER " + label).encode())
            fps = Fraction(len(rows), 15) if i == 4 else Fraction(6)
            duration = Fraction(len(rows)) / fps
            receipt = dict(path=str(path), sha256=r.sha(path), bytes=path.stat().st_size, frames=len(rows),
                fps_rational=r.exact(fps), duration_s_exact=r.exact(duration), uniform_model_time=False,
                all_saved_states_shown=True)
            receipts.append(receipt)
            shape = (1320, 720) if i >= 3 else (720, 820)
            reports.append(dict(receipt, metadata=dict(codec_name="h264", pix_fmt="yuv420p", width=shape[0], height=shape[1],
                avg_frame_rate=r.exact(fps), nb_frames=str(len(rows)), duration_ts=int(duration * 6000), time_base="1/6000"),
                full_decode_exit_code=0, decoded_frames=len(rows), decode_stderr=""))
        previews = []
        for name, index in zip(("initial.png", "peak_water.png", "final.png"), (0, 1, 2)):
            path = output / name; path.write_bytes(("SYNTHETIC PREVIEW PLACEHOLDER " + name).encode())
            previews.append(dict(path=str(path), sha256=r.sha(path), bytes=path.stat().st_size,
                source_index=index, physical_time_s_hex=rows[index]["physical_time_s_hex"]))
        partial = output / r.OLD_PARTIAL_NAME; partial.write_bytes(b"SYNTHETIC INTERRUPTED PARTIAL; PRESERVE")
        baseline = dict(schema="masy.single_history_render_recovery_baseline.v1", receipts=receipts, previews=previews,
            partial=dict(path=str(partial), sha256=r.sha(partial), bytes=partial.stat().st_size), bounds=bounds)
        files = {"previous_source": ("render_history_02.py", "# SYNTHETIC SOURCE\n"),
            "previous_plan": ("plan_02_LOCAL_ONLY.json", '{}\n'),
            "previous_stdout": ("render.stdout_LOCAL_ONLY.log", ''.join(json.dumps(x) + '\n' for x in receipts)),
            "media_verification": ("completed_five_media_verification_LOCAL_ONLY.json", json.dumps(dict(
                accepted_completed_movies=5, remaining_movie="constant_model_time", models_touched=False, reports=reports)))}
        for key, (name, content) in files.items():
            path = root / name; path.write_text(content); baseline[key] = dict(path=str(path), sha256=r.sha(path))
        refs = {x["path"]: x["sha256"] for x in receipts + previews + [baseline["partial"]]}
        refs.update({baseline[k]["path"]: baseline[k]["sha256"] for k in files})
        with patch.object(r, "TASK", root), patch.object(r, "PREVIOUS_SOURCE_SHA", baseline["previous_source"]["sha256"]), \
                patch.object(r, "PREVIOUS_PLAN_SHA", baseline["previous_plan"]["sha256"]):
            yield root, output, rows, bounds, baseline, refs


class RecoveryMetadataTests(unittest.TestCase):
    def check(self, output, rows, bounds, baseline, refs):
        return r.validate_existing(baseline, output, rows, 6, 1, bounds, refs)

    def test_exact_five_and_three_previews_return_unchanged_without_any_write(self):
        with recovery_fixture() as (_, output, rows, bounds, baseline, refs):
            before = {x.name: x.read_bytes() for x in output.iterdir()}
            prior, previews = self.check(output, rows, bounds, baseline, refs)
            self.assertEqual(prior, baseline["receipts"])
            self.assertEqual(previews, baseline["previews"])
            self.assertEqual(len(prior), 5)
            self.assertEqual(before, {x.name: x.read_bytes() for x in output.iterdir()})
            self.assertFalse((output / r.FINAL_NAME).exists())
            self.assertFalse((output / r.RETRY_PARTIAL_NAME).exists())

    def test_tampering_any_completed_movie_png_or_old_partial_fails_closed(self):
        for kind, index in (("receipts", 0), ("receipts", 4), ("previews", 1), ("partial", None)):
            with self.subTest(kind=kind, index=index), recovery_fixture() as (_, output, rows, bounds, baseline, refs):
                ref = baseline[kind] if index is None else baseline[kind][index]
                Path(ref["path"]).write_bytes(b"CHANGED SYNTHETIC OLD OUTPUT")
                with self.assertRaises(ValueError): self.check(output, rows, bounds, baseline, refs)

    def test_partial_or_changed_prior_receipt_cannot_count_as_completed(self):
        for kind in ("sixth", "duplicate", "wrong_fps", "short_decode", "wrong_tick_duration", "changed_stdout"):
            with self.subTest(kind=kind), recovery_fixture() as (root, output, rows, bounds, baseline, refs):
                if kind == "sixth": baseline["receipts"].append(copy.deepcopy(baseline["receipts"][0]))
                elif kind == "duplicate": baseline["receipts"][1] = copy.deepcopy(baseline["receipts"][0])
                elif kind == "wrong_fps": baseline["receipts"][0]["fps_rational"] = "12/1"
                elif kind == "changed_stdout": (root / "render.stdout_LOCAL_ONLY.log").write_text('{}\n')
                else:
                    path = root / "completed_five_media_verification_LOCAL_ONLY.json"
                    verification = json.loads(path.read_text())
                    if kind == "short_decode": verification["reports"][0]["decoded_frames"] -= 1
                    else: verification["reports"][0]["metadata"]["duration_ts"] -= 1
                    path.write_text(json.dumps(verification))
                    baseline["media_verification"]["sha256"] = refs[str(path)] = r.sha(path)
                with self.assertRaises(ValueError): self.check(output, rows, bounds, baseline, refs)

    def test_changed_bounds_preview_source_or_prior_source_refused(self):
        for kind in ("bounds", "preview_clock", "source"):
            with self.subTest(kind=kind), recovery_fixture() as (_, output, rows, bounds, baseline, refs):
                if kind == "bounds": bounds = dict(bounds, delta_mm=[-2, 2])
                elif kind == "preview_clock": baseline["previews"][1]["physical_time_s_hex"] = (99.).hex()
                else: baseline["previous_source"]["sha256"] = "0" * 64
                with self.assertRaises(ValueError): self.check(output, rows, bounds, baseline, refs)

    def test_atomic_publication_never_overwrites_and_preserves_interrupted_partial(self):
        with recovery_fixture() as (_, output, _, _, baseline, _):
            original_partial = Path(baseline["partial"]["path"])
            before = original_partial.read_bytes()
            retry = output / r.RETRY_PARTIAL_NAME; retry.write_bytes(b"SYNTHETIC NEW COMPLETE MOVIE")
            final = output / r.FINAL_NAME; final.write_bytes(b"SYNTHETIC CONCURRENT DESTINATION")
            with self.assertRaises(FileExistsError): r.publish_no_overwrite(retry, final)
            self.assertEqual(final.read_bytes(), b"SYNTHETIC CONCURRENT DESTINATION")
            self.assertTrue(retry.exists()); final.unlink()
            r.publish_no_overwrite(retry, final)
            self.assertEqual(final.read_bytes(), b"SYNTHETIC NEW COMPLETE MOVIE")
            self.assertFalse(retry.exists())
            self.assertEqual(original_partial.read_bytes(), before)


if __name__ == "__main__":
    unittest.main()
