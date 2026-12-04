"""Scalar restart records must not lose a clock, ledger, receipt or identity."""
from fractions import Fraction
import math
from pathlib import Path
import tempfile
from types import MappingProxyType
import unittest

from masy import paired_restart as r
from masy.paired_terrain_runner import _clock, wind_api, PairedRunError


class RestartEnvelopeTests(unittest.TestCase):
    def envelope(self):
        names = ("wind_1", "water_1", "wind_2")
        intervals = ((0.0, 7200.0), (7200.0, 9923.599999999991), (9923.599999999991, 17123.59999999999))
        state = dict(accepted=[dict(event_id=k, event_type="wind" if i % 2 == 0 else "water", clocks=_clock(*intervals[i]))
            for i, k in enumerate(names)], counters={"water_occurrences": 1}, rain_m3=1.0, drainage_m3=0.25,
            export_m3=0.5, water_export_exact=Fraction(1, 2), sediment_export_exact=[Fraction(2**80 + 1, 7)],
            wind_export_exact=[Fraction(0)], wind_input_exact=[Fraction(0)])
        return dict(schema=r.SCHEMA, identity={"axes": (259, 202), "source": "a" * 64},
            native=dict(directory="after_03_wind_2.native", manifest_sha256="b" * 64),
            receipts=dict(file="after_03_wind_2.receipts.json", sha256="c" * 64), next_event_index=3,
            head=dict(role="boundary", time_s_hex=intervals[-1][-1].hex(), topology_sha256="d" * 64),
            state=state, setup={"diagnostic_nan": float("nan"), "signed_zero": -0.0}, initial_inventory_hex=[(5.0).hex()],
            epoch={"kind": "original", "prefix_accounting_complete": True}, outputs={}, parent_envelope_sha256=None)

    def test_exact_scalar_roundtrip_and_tuple_identity(self):
        value = self.envelope()
        with tempfile.TemporaryDirectory() as directory:
            p = Path(directory)
            receipt = dict(schema=r.RECEIPTS_SCHEMA, occurrences=[], winds=[], closures=[], closure_history=[])
            a = r.publish_record(p / value["receipts"]["file"], receipt)
            value["receipts"]["sha256"] = a["sha256"]
            ref = r.publish_record(p / "boundary.json", value)
            loaded, _, _ = r.read_restart(ref["path"], ref["sha256"], expected_identity=value["identity"])
            self.assertEqual(loaded["state"]["sediment_export_exact"], value["state"]["sediment_export_exact"])
            self.assertEqual(loaded["head"], value["head"])
            self.assertTrue(math.isnan(loaded["setup"]["diagnostic_nan"]))
            self.assertEqual(loaded["setup"]["signed_zero"].hex(), (-0.0).hex())
            self.assertEqual(r.canonical(loaded), r.canonical(value))

    def test_generic_native_mapping_result(self):
        self.assertEqual(r._field(MappingProxyType({"manifest_sha256": "a" * 64}), "manifest_sha256"), "a" * 64)

    def test_donor_choice_cannot_rebind_an_off_checkpoint(self):
        value = self.envelope()
        with tempfile.TemporaryDirectory() as directory:
            p = Path(directory)
            receipt = dict(schema=r.RECEIPTS_SCHEMA, occurrences=[], winds=[], closures=[], closure_history=[])
            a = r.publish_record(p / value["receipts"]["file"], receipt)
            value["receipts"]["sha256"] = a["sha256"]
            ref = r.publish_record(p / "boundary.json", value)
            selected = {**value["identity"], "hydraulic_limiter": "donor"}
            with self.assertRaisesRegex(r.RestartError, "identity differ"):
                r.read_restart(ref["path"], ref["sha256"], expected_identity=selected)
            restored, _, _ = r.read_restart(ref["path"], ref["sha256"], expected_identity=value["identity"])
            self.assertEqual(r.canonical(restored), r.canonical(value))

    def test_profiles_preserve_the_old_source_pin(self):
        old, donor = wind_api("off"), wind_api("donor")
        self.assertEqual(old.SYRUP_PACKAGE_SHA256,
                         "42815baa941ce14d82334ed1c38efbec26076a1dd978e761ae5b2d723bbaabee")
        self.assertNotEqual(old.PROFILE, donor.PROFILE)
        self.assertNotEqual(old.SYRUP_PACKAGE_SHA256, donor.SYRUP_PACKAGE_SHA256)
        with self.assertRaises(PairedRunError):
            wind_api("clip")

    def test_wrong_hash_and_duplicate_publication_do_not_overwrite(self):
        with tempfile.TemporaryDirectory() as directory:
            p = Path(directory) / "record.json"
            ref = r.publish_record(p, {"clock": 1.0})
            old = p.read_bytes()
            with self.assertRaises(r.RestartError):
                r.read_record(p, "0" * 64)
            with self.assertRaises(r.RestartError):
                r.publish_record(p, {"clock": 2.0})
            self.assertEqual(p.read_bytes(), old)
            self.assertEqual(r.read_record(p, ref["sha256"]), {"clock": 1.0})

    def test_cursor_clock_and_nonfinite_accounting_are_refused(self):
        for field, replacement in (("next_event_index", 2), ("head", dict(role="boundary", time_s_hex=(2.0).hex(),
                                                    topology_sha256="d" * 64))):
            v = self.envelope();v[field] = replacement
            with self.assertRaises(r.RestartError):
                r.validate_envelope(v)
        v = self.envelope();v["state"]["rain_m3"] = float("nan")
        with self.assertRaises(r.RestartError):
            r.validate_envelope(v)

    def test_symlink_record_is_not_followed(self):
        with tempfile.TemporaryDirectory() as directory:
            p = Path(directory);ref = r.publish_record(p / "real.json", {"a": 1})
            (p / "alias.json").symlink_to(p / "real.json")
            with self.assertRaises(OSError):
                r.read_record(p / "alias.json", ref["sha256"])


if __name__ == "__main__":
    unittest.main()
