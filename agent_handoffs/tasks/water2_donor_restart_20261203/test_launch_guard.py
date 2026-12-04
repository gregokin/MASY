"""The real cold launcher must refuse prefix replay before any GPU work."""
from pathlib import Path
import hashlib
import importlib.util
import tempfile
import unittest

from masy import paired_restart as records

T = Path(__file__).resolve().parent


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


launch = module("donor_water2_launch", T / "launch_water2.py")
fixtures = module("restart_fixture", T / "masy_worktree/tests/test_paired_restart.py")
LOCK, INPUT = "e" * 64, "f" * 64


class GuardTests(unittest.TestCase):
    def checkpoint(self, directory, cursor=3, limiter="donor", epoch="legacy_wind2_recovery"):
        value = fixtures.RestartEnvelopeTests().envelope()
        value["identity"].update(hydraulic_limiter=limiter,
            source_lock_sha256=LOCK, input_manifest_sha256=INPUT)
        value["next_event_index"] = cursor
        value["state"]["accepted"] = value["state"]["accepted"][:cursor]
        value["head"]["time_s_hex"] = (value["state"]["accepted"][-1]["clocks"]["end_s_hex"]
                                           if cursor else (0.0).hex())
        value["epoch"]["kind"] = epoch
        receipt = dict(schema=records.RECEIPTS_SCHEMA, occurrences=[], winds=[], closures=[], closure_history=[])
        ref = records.publish_record(directory / value["receipts"]["file"], receipt)
        value["receipts"]["sha256"] = ref["sha256"]
        return records.publish_record(directory / "checkpoint.json", value)

    def test_only_donor_wind2_boundary_is_eligible_and_refusals_do_not_mutate(self):
        for cursor in range(4):
            with self.subTest(cursor=cursor), tempfile.TemporaryDirectory() as directory:
                ref = self.checkpoint(Path(directory), cursor)
                before = Path(ref["path"]).read_bytes()
                if cursor == 3:
                    self.assertEqual(launch.validate_checkpoint(ref, LOCK, INPUT)["next_event_index"], 3)
                else:
                    with self.assertRaisesRegex(ValueError, "original wind2"):
                        launch.validate_checkpoint(ref, LOCK, INPUT)
                self.assertEqual(Path(ref["path"]).read_bytes(), before)

    def test_limiter_epoch_lock_and_inputs_cannot_be_rebound(self):
        for limiter, epoch, lock, inputs in (("off", "legacy_wind2_recovery", LOCK, INPUT),
                ("donor", "original", LOCK, INPUT), ("donor", "legacy_wind2_recovery", "a" * 64, INPUT),
                ("donor", "legacy_wind2_recovery", LOCK, "a" * 64)):
            with self.subTest(limiter=limiter, epoch=epoch, lock=lock, inputs=inputs), tempfile.TemporaryDirectory() as directory:
                ref = self.checkpoint(Path(directory), limiter=limiter, epoch=epoch)
                with self.assertRaisesRegex(ValueError, "original wind2"):
                    launch.validate_checkpoint(ref, lock, inputs)

    def test_empty_missing_duplicate_or_changed_evidence_is_refused(self):
        with self.assertRaises(ValueError):
            launch.validate_evidence([])
        with tempfile.TemporaryDirectory() as directory:
            p = Path(directory) / "receipt.txt"
            p.write_text("synthetic source-only check")
            refs = [dict(role=role, path=str(p), sha256=hashlib.sha256(p.read_bytes()).hexdigest())
                    for role in launch.REQUIRED_EVIDENCE]
            launch.validate_evidence(refs)
            for invalid in (refs[1:], refs + refs[:1], [{**refs[0], "sha256": "0" * 64}, *refs[1:]]):
                with self.assertRaises(ValueError):
                    launch.validate_evidence(invalid)


if __name__ == "__main__":
    unittest.main()
