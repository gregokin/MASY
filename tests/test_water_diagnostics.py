"""Failure evidence must not alter native calls, results or rejection identity."""
from dataclasses import dataclass
import json
import hashlib
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from masy.water_diagnostics import WaterDiagnostics, metadata


@dataclass
class EvolveResult:
    state: object
    last_record: object
    n_rejected_attempts: int
    rejections: tuple
    reached_target: bool = False
    stop_reason: str = "min_dt"


class Rejected(RuntimeError):
    pass


class WaterDiagnosticTests(unittest.TestCase):
    def test_all_rejections_survive_native_retention_limit_and_adapter_restores(self):
        error = Rejected("underlying rejection, including complete diagnostic text")
        calls = []
        state = SimpleNamespace(t_s=17.25)
        returned = SimpleNamespace(state=SimpleNamespace(t_s=17.5), record=object())

        class Event:
            def step(self, *args, **kwargs):
                calls.append((args, kwargs))
                if len(calls) <= 101:
                    raise error
                return returned

        event = Event()
        with tempfile.TemporaryDirectory() as directory:
            log = WaterDiagnostics(Path(directory) / "messages.jsonl")
            with log.observe_steps(event, event_id="water_2", occurrence_kind="storm"):
                for _ in range(101):
                    with self.assertRaises(Rejected) as caught:
                        event.step(state, 0.0, 0.001, t_end_s=18.0)
                    self.assertIs(caught.exception, error)
                self.assertIs(event.step(state, 0.0, 0.25), returned)
            self.assertNotIn("step", event.__dict__)
            log.evolve_result(EvolveResult(returned.state, None, 101, ({"reason": "first"},) * 100),
                              event_id="water_2", occurrence_kind="storm", call=1, start_s=17.25)
            log.close()
            rows = [json.loads(line) for line in log.path.read_text().splitlines()]
            self.assertEqual(len(rows), 102)
            self.assertEqual(rows[100]["message"], str(error))
            self.assertIn("Rejected", rows[100]["traceback"])
            self.assertEqual(rows[100]["dt_tried_s_hex"], (0.001).hex())
            self.assertEqual(rows[-1]["native_rejection_messages_omitted"], 1)
            self.assertEqual(rows[-1]["observed_step_exceptions"], 101)
            self.assertEqual(calls[0], ((state, 0.0, 0.001), {"t_end_s": 18.0}))
            self.assertEqual(len(calls), 102)

    def test_logging_failure_preserves_native_error_and_stops_before_next_mutation(self):
        error = Rejected("native error")
        calls = []
        event = SimpleNamespace(step=lambda *a, **k: None)

        def step(*args, **kwargs):
            calls.append(True)
            raise error

        event.step = step
        with tempfile.TemporaryDirectory() as directory:
            log = WaterDiagnostics(Path(directory) / "messages.jsonl", max_bytes=1)
            with log.observe_steps(event, event_id="water_2", occurrence_kind="storm"):
                with self.assertRaises(Rejected) as caught:
                    event.step(SimpleNamespace(t_s=1.0), 0.0, 0.1)
                self.assertIs(caught.exception, error)
                with self.assertRaises(OSError):
                    event.step(SimpleNamespace(t_s=1.0), 0.0, 0.05)
            self.assertIs(event.step, step)
            self.assertEqual(len(calls), 1)
            log.close()

    def test_array_metadata_never_downloads_or_prints_values(self):
        class DeviceArray:
            shape, dtype = (3, 10), "float64"
            __cuda_array_interface__ = {}

            def __array__(self):
                raise AssertionError("device data must not be downloaded")

            def __repr__(self):
                raise AssertionError("device values must not be printed")

        self.assertEqual(metadata(DeviceArray()),
                         {"array_shape": [3, 10], "dtype": "float64", "backend": "cuda"})

    def test_failed_fsync_latches_and_prevents_the_next_native_attempt(self):
        native_error, disk_error = Rejected("native rejection"), OSError("fsync failed")
        calls = []

        def step(*_args, **_kwargs):
            calls.append(True)
            raise native_error

        event = SimpleNamespace(step=step)
        with tempfile.TemporaryDirectory() as directory:
            log = WaterDiagnostics(Path(directory) / "messages.jsonl")
            with patch("masy.water_diagnostics.os.fsync", side_effect=disk_error):
                with log.observe_steps(event, event_id="water_2", occurrence_kind="storm"):
                    with self.assertRaises(Rejected) as caught:
                        event.step(SimpleNamespace(t_s=1.0), 0.0, 0.1)
                    self.assertIs(caught.exception, native_error)
                    self.assertIs(log.failed, disk_error)
                    with self.assertRaises(OSError) as failed:
                        event.step(SimpleNamespace(t_s=1.0), 0.0, 0.05)
                    self.assertIs(failed.exception, disk_error)
            self.assertEqual(len(calls), 1)
            log.close()

    def test_host_numpy_scalars_and_nonfinite_values_are_preserved(self):
        import numpy as np
        self.assertEqual(metadata(np.float64(1.25)), {"float_hex": (1.25).hex()})
        self.assertEqual(metadata(np.int64(7)), 7)
        self.assertEqual(metadata(np.array(float("nan"))), {"float_hex": "nan"})
        self.assertEqual(metadata(np.float64(float("inf"))), {"float_hex": "inf"})

    def test_record_construction_failure_latches_without_masking_native_error(self):
        class BadMessage(Rejected):
            def __str__(self):
                raise ValueError("message could not be formatted")

        error = BadMessage()
        calls = []

        def step(*_args, **_kwargs):
            calls.append(True)
            raise error

        event = SimpleNamespace(step=step)
        with tempfile.TemporaryDirectory() as directory:
            log = WaterDiagnostics(Path(directory) / "messages.jsonl")
            with log.observe_steps(event, event_id="water_2", occurrence_kind="storm"):
                with self.assertRaises(BadMessage) as caught:
                    event.step(SimpleNamespace(t_s=1.0), 0.0, 0.1)
                self.assertIs(caught.exception, error)
                with self.assertRaises(ValueError):
                    event.step(SimpleNamespace(t_s=1.0), 0.0, 0.05)
            self.assertEqual(len(calls), 1)
            log.close()

    def test_rotated_parts_keep_every_record_in_order_below_per_file_cap(self):
        with tempfile.TemporaryDirectory() as directory:
            log = WaterDiagnostics(Path(directory) / "messages.jsonl", max_bytes=1024, part_bytes=80)
            for i in range(8):
                log.write("message", number=i)
            log.close()
            rows = [json.loads(line) for p in log.parts for line in p.read_text().splitlines()]
            self.assertEqual([r["number"] for r in rows], list(range(8)))
            self.assertGreater(len(log.parts), 1)
            self.assertTrue(all(p.stat().st_size <= 80 for p in log.parts))
            self.assertEqual(sum(p.stat().st_size for p in log.parts), log.bytes)

    def test_replay_gate_accepts_integer_arrays_and_rejects_signed_zero_or_clock_changes(self):
        import numpy as np
        from masy.paired_terrain_runner import _Run, PairedRunError
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            original = root / "original.npz"
            current = root / "boundary_wind_1_LOCAL_ONLY.npz"
            np.savez(original, counter=np.array([2], dtype=np.int64), value=np.array([0.0]))
            current.write_bytes(original.read_bytes())
            ref = dict(path=str(original), sha256=hashlib.sha256(original.read_bytes()).hexdigest(),
                       time_s_hex=(7200.0).hex())
            manifest = root / "reference.json"
            manifest.write_text(json.dumps(dict(schema="masy.water_retry_reference.v1",
                boundaries={k: ref for k in ("wind_1", "water_1", "wind_2")})))
            args = SimpleNamespace(detailed_water_diagnostics=False, replay_reference=str(manifest),
                replay_reference_sha256=hashlib.sha256(manifest.read_bytes()).hexdigest())
            run = _Run(root, args, {}, None)
            run.policy = SimpleNamespace(admit=lambda *_args, **_kwargs: None)
            run.check_replay_boundary(SimpleNamespace(t_s=7200.0), "wind_1")
            np.savez(current, counter=np.array([2], dtype=np.int64), value=np.array([-0.0]))
            with self.assertRaisesRegex(PairedRunError, "array differ"):
                run.check_replay_boundary(SimpleNamespace(t_s=7200.0), "wind_1")
            with self.assertRaisesRegex(PairedRunError, "clock differs"):
                run.check_replay_boundary(SimpleNamespace(t_s=7200.1), "wind_1")


if __name__ == "__main__":
    unittest.main()
