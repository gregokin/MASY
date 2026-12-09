"""Synthetic CPU tests; no production evidence/terrain/frames/GPUs are read."""
from pathlib import Path
from fractions import Fraction
import copy
import hashlib
import importlib.util
import json
import tempfile
import unittest
from unittest.mock import patch

PATH = Path(__file__).resolve().parent / "render_history_02.py"
SPEC = importlib.util.spec_from_file_location("single_history_test_subject", PATH)
r = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(r)


def fixture():
    ends = [7200., 8000., 15200., 16100.]
    events, rows = [], []
    prior = 0.
    def row(t, phase, event):
        return dict(physical_time_s=t, physical_time_s_hex=t.hex(), phase=phase,
            event_id=event, sha256=("%064x" % len(rows)))
    rows.append(row(0., "initial", None))
    for i, (event, end) in enumerate(zip(r.EVENTS, ends)):
        events.append(dict(event_id=event, event_type="wind" if i % 2 == 0 else "water",
            clocks=dict(start_s_hex=prior.hex(), end_s_hex=end.hex(),
                        realized_elapsed_s=str(Fraction(end) - Fraction(prior)))))
        rows.append(row(prior, "wind_start" if i % 2 == 0 else "water_start", event))
        rows.append(row((prior + end) / 2, "wind_block" if i % 2 == 0 else "water_step", event))
        rows.append(row(end, "boundary", event))
        prior = end
    rows.append(row(ends[-1], "final", None))
    hashes = {"CPU_FIXTURE_ONLY": "a" * 64}
    proof = dict(completion_verified=True, genuine_original_parent_wait=True, run_dir=str(r.RUN),
        lock_sha256=r.LOCK_SHA, inputs_sha256=r.INPUT_SHA, initial_holder_digest_sha256=r.HOLDER_SHA, receipts=hashes)
    guard = dict(success=True, complete=True, physical_completion_claimed=True, sources_unchanged_at_exit=True,
        model_exit_code=0, violations=[], errors=[], pause=None, hold_error=False, held_at_exit=False,
        reaping=dict(verified=True, original_popen_verified=True))
    native = dict(complete=True, physical_complete=True, movie_history_complete=True, prefix_accounting_complete=True,
        profile=r.PROFILE, scenario_kind="wind", plants=False, source_lock=dict(lock_sha256=r.LOCK_SHA),
        input_manifest_sha256=r.INPUT_SHA, initial_full_holder_digest=dict(sha256=r.HOLDER_SHA),
        sediment_budget=dict(closes_within_native_bounds=True), accepted_events=events,
        movie_history=dict(manifest_sha256="b" * 64, complete=True, frame_count=len(rows)))
    return rows, proof, guard, native, hashes


class NativeEvidenceTests(unittest.TestCase):
    def test_full_original_completion_and_exact_boundary_clock_gate(self):
        rows, proof, guard, native, hashes = fixture()
        r.completion(proof, guard, native, receipt_hashes=hashes, manifest_sha256="b" * 64)
        r.validate_rows(rows, native)

    def test_incomplete_reaping_changed_source_epoch_and_receipt_refused(self):
        mutations = [lambda p, g, n: p.update(genuine_original_parent_wait=False),
            lambda p, g, n: p["receipts"].update(CPU_FIXTURE_ONLY="f" * 64),
            lambda p, g, n: g.update(errors=["CPU_FIXTURE_ERROR"]),
            lambda p, g, n: g.update(pause={"reason": "fixture"}),
            lambda p, g, n: g["reaping"].update(original_popen_verified=False),
            lambda p, g, n: n.update(prefix_accounting_complete=False),
            lambda p, g, n: n["source_lock"].update(lock_sha256="c" * 64),
            lambda p, g, n: n["movie_history"].update(manifest_sha256="d" * 64),
            lambda p, g, n: n.update(verification_failure="fixture")]
        for mutate in mutations:
            rows, proof, guard, native, hashes = fixture()
            hashes = dict(hashes)
            mutate(proof, guard, native)
            with self.assertRaises(ValueError):
                r.completion(proof, guard, native, receipt_hashes=hashes, manifest_sha256="b" * 64)

    def test_boundary_dropped_final_clock_or_hex_changed_refused(self):
        for change in ("boundary", "final", "hex", "clock_gap", "count"):
            with self.subTest(change=change):
                rows, _, _, native, _ = fixture()
                if change == "boundary": rows[3]["event_id"] = "wrong"
                elif change == "final": rows[-1]["physical_time_s_hex"] = (20000.).hex()
                elif change == "hex": rows[1]["physical_time_s_hex"] = (.1).hex()
                elif change == "count": native["movie_history"]["frame_count"] += 1
                else: native["accepted_events"][1]["clocks"]["start_s_hex"] = (7201.).hex()
                with self.assertRaises(ValueError): r.validate_rows(rows, native)


class ModelTimeTests(unittest.TestCase):
    def test_null_event_final_frame_has_the_final_landscape_caption(self):
        self.assertEqual(r.event_label(None, "final"), "final landscape")
        self.assertEqual(r.event_label(None, "initial"), "initial landscape")
        self.assertEqual(r.event_label("water_2", "boundary"), "water_2")

    def test_exact_uniform_ratio_all_events_endpoint_and_causal_saved_states(self):
        rows, _, _, native, _ = fixture()
        mapping, step = r.uniform_mapping(rows, native["accepted_events"])
        self.assertEqual(len(mapping), 450)
        self.assertEqual(Fraction(450, 30), 15)
        self.assertEqual(mapping[0]["source_index"], 0, "duplicate initial clock must preserve original initial endpoint")
        self.assertEqual(mapping[-1]["source_index"], len(rows) - 1)
        self.assertEqual(Fraction(mapping[-1]["model_clock_s_exact"]), Fraction(16100))
        clocks = [Fraction(item["model_clock_s_exact"]) for item in mapping]
        self.assertEqual(set(b - a for a, b in zip(clocks, clocks[1:])), {step})
        self.assertEqual({item["event_id"] for item in mapping}, set(r.EVENTS))
        times = [Fraction.from_float(row["physical_time_s"]) for row in rows]
        for item, clock in zip(mapping, clocks):
            index = item["source_index"]
            self.assertLessEqual(times[index], clock)
            if index + 1 < len(rows) and item["video_frame"]:
                self.assertGreater(times[index + 1], clock)
            self.assertEqual(item["source_time_s_hex"], rows[index]["physical_time_s_hex"])
        self.assertLess(len({item["source_index"] for item in mapping}), len(mapping), "coarse saved surfaces must be held")

    def test_latest_equal_time_state_wins_except_original_initial_endpoint(self):
        rows, _, _, native, _ = fixture()
        # Put an exact saved-time duplicate on uniform sample1.
        time = float(Fraction(16100, 449))
        special = [dict(rows[0]), dict(rows[0]),
            dict(rows[0], physical_time_s=time, physical_time_s_hex=time.hex()),
            dict(rows[0], physical_time_s=time, physical_time_s_hex=time.hex()), rows[-1]]
        special[-1] = dict(special[-1], physical_time_s=449., physical_time_s_hex=(449.).hex())
        special[2] = dict(special[2], physical_time_s=1., physical_time_s_hex=(1.).hex())
        special[3] = dict(special[3], physical_time_s=1., physical_time_s_hex=(1.).hex())
        mapping, _ = r.uniform_mapping(special, native["accepted_events"])
        self.assertEqual(mapping[0]["source_index"], 0)
        self.assertEqual(mapping[1]["source_index"], 3)


class LocalFieldValidationTests(unittest.TestCase):
    def test_nonfinite_json_including_exponent_overflow_refused(self):
        with tempfile.TemporaryDirectory() as temp:
            p = Path(temp) / "synthetic.json"
            for token in ("NaN", "Infinity", "-Infinity", "1e999"):
                p.write_text('{"fixture":' + token + '}')
                with self.assertRaises(ValueError): r.read_json(p)

    def test_real_numpy_tiny_saved_field_validation_and_hash_refusal(self):
        import numpy as np
        mask = np.array([[True, False], [True, True]])
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp); p = root / "fixture.npz"
            z = np.arange(4, dtype=np.float64).reshape(2, 2)
            h = np.array([[.001, 0.], [0., .002]], dtype=np.float64)
            np.savez_compressed(p, elevation_m=z, water_depth_m=h)
            row = dict(file=p.name, sha256=r.sha(p))
            actual_z, actual_h = r.frame(root, row, mask, np)
            self.assertEqual(actual_z.tobytes(), z.tobytes())
            self.assertEqual(actual_h.tobytes(), h.tobytes())
            h[0, 1] = .1
            np.savez_compressed(p, elevation_m=z, water_depth_m=h)
            with self.assertRaises(ValueError): r.frame(root, row, mask, np)
            row["sha256"] = r.sha(p)
            with self.assertRaises(ValueError): r.frame(root, row, mask, np)


if __name__ == "__main__":
    unittest.main()
