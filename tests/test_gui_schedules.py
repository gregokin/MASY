"""Versioned schedule library and case bindings. Fixture-only; no model runs.

Forcing numbers below are illustrative test fixtures, not defaults.
"""
from pathlib import Path
import copy
import json
import sqlite3
import sys
import tempfile
import unittest
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from masy.dense_schedule import SCHEDULE_SCHEMA, DenseSchedule, DenseScheduleError
from masy.gui import schedules
from masy.gui.documents import GuiError
from masy.gui.service import Service

ROOTS = {"maple": "/missing-maple", "syrup": "/missing-syrup", "leaf": "/missing-leaf"}


def wind(duration):
    return {"kind": "wind", "duration_s": duration, "shear_velocity_m_s": 0.4, "direction_deg_cw_from_north": 270.0}


def rain(duration, guard=600.0):
    return {"kind": "rain", "intervals": [{"duration_s": duration, "intensity_mm_h": 20.0}], "recession_guard_s": guard}


def doc(*events):
    return {"schema": SCHEDULE_SCHEMA, "events": list(events)}


class ScheduleBase(unittest.TestCase):
    limits = None

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        patch = mock.patch("masy.gui.native.Native.call", return_value={"native_validation": False, "manual_parameters": False})
        patch.start()
        self.addCleanup(patch.stop)
        self.service = Service(self.root / "lib", ROOTS, limits=self.limits)
        self.store = self.service.store

    def code(self, fn, *args):
        with self.assertRaises(GuiError) as err:
            fn(*args)
        return err.exception

    def tamper(self, schedule_id, revision, change):
        with sqlite3.connect(self.store.db) as db:
            key = f"{schedule_id}/{revision:010d}"
            payload = json.loads(db.execute("SELECT payload FROM records WHERE kind='schedule_revision' AND id=?",
                                            (key,)).fetchone()[0])
            change(payload)
            db.execute("UPDATE records SET payload=? WHERE kind='schedule_revision' AND id=?", (json.dumps(payload), key))


class DraftAndValidationTests(ScheduleBase):
    def test_incomplete_draft_is_saved_with_actual_validator_finding_and_no_invented_fields(self):
        draft = doc({"kind": "rain", "intervals": [{"duration_s": 60.0}]}, {"kind": "wind", "duration_s": None})
        saved = schedules.create(self.service, {"name": "Draft", "schedule": draft})
        self.assertFalse(saved["validation"]["valid"])
        with self.assertRaises(DenseScheduleError) as actual:
            DenseSchedule.from_input(draft)
        self.assertEqual(saved["validation"]["findings"][0]["code"], actual.exception.code)
        # Missing physical fields stay missing; nothing is filled in.
        self.assertEqual(saved["document"], draft)
        self.assertEqual(schedules.get(self.store, saved["schedule_id"]), saved)

    def test_default_create_is_an_empty_invalid_draft(self):
        saved = schedules.create(self.service, {"name": "Empty"})
        self.assertEqual(saved["document"], doc())
        self.assertEqual(saved["validation"]["findings"][0]["code"], "empty_schedule")

    def test_valid_schedule_reports_the_validator_digest_and_record(self):
        value = doc(wind(10.0), rain(120.0), wind(5))
        saved = schedules.create(self.service, {"name": "Valid", "schedule": value})
        expected = DenseSchedule.from_input(copy.deepcopy(value))
        self.assertTrue(saved["validation"]["valid"])
        self.assertEqual(saved["validation"]["schedule_sha256"], expected.digest)
        shown = schedules.preview(self.service, {"schedule": value, "mode": "maple_syrup"})
        self.assertEqual(shown["record"], expected.as_record())
        self.assertEqual(shown["mode_findings"], [])
        self.assertTrue(any("not a planned event duration" in n for n in shown["notes"]))

    def test_refuses_absolute_unknown_nested_and_bool_values_even_in_drafts(self):
        cases = [
            (doc({**wind(1.0), "start_time_s": 0.0}), "schedule_absolute_time"),
            (doc({**wind(1.0), "date": "2026-01-01"}), "schedule_absolute_time"),
            ({**doc(), "epoch": 0}, "schedule_absolute_time"),
            (doc({**wind(1.0), "gust": 2.0}), "schedule_key"),
            (doc({**wind(1.0), "duration_s": {"nested": [1, 2]}}), "schedule_value"),
            (doc({**wind(1.0), "duration_s": True}), "schedule_value"),
            (doc({**wind(1.0), "duration_s": "10"}), "schedule_value"),
            (doc({"kind": "rain", "intervals": [{"duration_s": 1.0, "extra": [{}]}]}), "schedule_key"),
            (doc({"kind": "snow"}), "schedule_event_kind"),
            ({"schema": "masy.daily_schedule.v1", "events": []}, "schedule_schema"),
        ]
        for value, code in cases:
            with self.subTest(code=code, value=value):
                self.assertEqual(self.code(schedules.create, self.service, {"name": "x", "schedule": value}).code, code)
        self.assertEqual(schedules.list_schedules(self.store), [])
        self.assertEqual(self.code(schedules.create, self.service, {"name": "x", "id": "f" * 32}).code,
                         "schedule_request")


class BudgetTests(ScheduleBase):
    limits = {"max_schedule_events": 3, "max_schedule_intervals": 2}

    def test_event_and_interval_budgets_include_imports(self):
        self.assertEqual(self.code(schedules.create, self.service,
                                   {"name": "x", "schedule": doc(*[wind(1.0)] * 4)}).status, 413)
        two_intervals = {"kind": "rain", "recession_guard_s": 1.0,
                         "intervals": [{"duration_s": 1.0, "intensity_mm_h": 1.0}] * 2}
        err = self.code(schedules.create, self.service, {"name": "x", "schedule": doc(two_intervals, rain(1.0))})
        self.assertEqual(err.code, "schedule_intervals_budget")
        donor = schedules.create(self.service, {"name": "Donor", "schedule": doc(wind(1.0), wind(2.0))})
        target = schedules.create(self.service, {"name": "Target", "schedule": doc(wind(3.0), wind(4.0))})
        err = self.code(schedules.import_events, self.service, target["schedule_id"],
                        {"base_revision": 1, "donor_schedule_id": donor["schedule_id"], "donor_revision": 1,
                         "indices": [0, 1], "strategy": "append"})
        self.assertEqual(err.code, "schedule_events_budget")
        self.assertEqual(schedules.get(self.store, target["schedule_id"]), target)


class JsonTransportTests(ScheduleBase):
    def test_json_text_normalizes_empty_draft_and_preserves_valid_native_record(self):
        empty = schedules.parse_text(self.service, {"text": '{"schema":"masy.dense_schedule.v1"}'})
        self.assertEqual(empty["document"], doc())
        self.assertFalse(empty["validation"]["valid"])
        value = doc(wind(10.0), rain(5.0))
        parsed = schedules.parse_text(self.service, {"text": json.dumps(value)})
        self.assertEqual(parsed["document"], value)
        self.assertEqual(parsed["validation"]["schedule_sha256"], DenseSchedule.from_input(value).digest)

    def test_lossy_json_numbers_and_duplicate_keys_refuse_before_browser_conversion(self):
        for value in (-0.0, 9007199254740993):
            with self.subTest(value=value):
                err = self.code(schedules.parse_text, self.service, {"text": json.dumps(doc(wind(value)))})
                self.assertEqual(err.code, "schedule_value")
        err = self.code(schedules.parse_text, self.service,
                        {"text": '{"schema":"masy.dense_schedule.v1","events":[],"events":[]}'})
        self.assertEqual(err.code, "schedule_json")
        self.assertEqual(schedules.list_schedules(self.store), [])


class VersionTests(ScheduleBase):
    def test_bool_ids_and_revisions_are_refused(self):
        saved = schedules.create(self.service, {"name": "S", "schedule": doc(wind(1.0))})
        sid = saved["schedule_id"]
        self.assertEqual(self.code(schedules.get, self.store, True).code, "schedule_id")
        self.assertEqual(self.code(schedules.get, self.store, sid, True).code, "schedule_revision")
        self.assertEqual(self.code(schedules.save, self.service, sid, {"base_revision": True, "name": "N"}).code,
                         "base_revision")
        self.assertEqual(self.code(schedules.list_revisions, self.store, sid, False).code, "revision_page")
        case = self.store.create("Case", "maple")
        self.assertEqual(self.code(schedules.attach, self.service, case["id"],
                                   {"base_revision": 1, "schedule_id": sid, "schedule_revision": True}).code,
                         "schedule_revision")

    def test_exact_saved_versions_parentage_and_noop_save(self):
        first = schedules.create(self.service, {"name": "S", "schedule": doc(wind(1.0))})
        sid = first["schedule_id"]
        second = schedules.save(self.service, sid, {"base_revision": 1, "schedule": doc(wind(1.0), rain(2.0))})
        self.assertEqual(second["revision"], 2)
        self.assertEqual(second["parent"], {"schedule_id": sid, "revision": 1, "revision_id": first["revision_id"]})
        self.assertEqual(schedules.get(self.store, sid, 1), first)
        self.assertEqual(schedules.get(self.store, sid), second)
        self.assertEqual(schedules.save(self.service, sid, {"base_revision": 2, "name": "S"}), second)
        # Restoring the older version records it as the parent of a new head.
        third = schedules.save(self.service, sid, {"base_revision": 2, "loaded_revision": 1,
                                                   "schedule": first["document"]})
        self.assertEqual((third["revision"], third["parent"]["revision"], third["previous_head"]["revision"]), (3, 1, 2))
        listing = schedules.list_revisions(self.store, sid)
        self.assertEqual([i["revision"] for i in listing["items"]], [3, 2, 1])
        self.assertEqual(listing["head_revision"], 3)
        self.assertEqual([s["revision"] for s in schedules.list_schedules(self.store)], [3])

    def test_concurrent_stale_save_from_another_process_view_is_refused(self):
        saved = schedules.create(self.service, {"name": "S", "schedule": doc(wind(1.0))})
        other = Service(self.root / "lib", ROOTS)  # independent Store/connection on the same library
        schedules.save(other, saved["schedule_id"], {"base_revision": 1, "schedule": doc(wind(2.0))})
        err = self.code(schedules.save, self.service, saved["schedule_id"],
                        {"base_revision": 1, "schedule": doc(wind(3.0))})
        self.assertEqual((err.code, err.status), ("revision_conflict", 409))
        head = schedules.get(self.store, saved["schedule_id"])
        self.assertEqual(head["document"], doc(wind(2.0)))
        self.assertEqual(schedules.get(self.store, saved["schedule_id"], 1), saved)
        self.assertEqual(schedules.list_revisions(self.store, saved["schedule_id"])["total"], 2)

    def test_damaged_revision_is_refused_but_other_versions_stay_listable(self):
        first = schedules.create(self.service, {"name": "S", "schedule": doc(wind(1.0))})
        sid = first["schedule_id"]
        schedules.save(self.service, sid, {"base_revision": 1, "schedule": doc(wind(2.0))})
        self.tamper(sid, 1, lambda p: p["document"]["events"][0].update(duration_s=99.0))
        err = self.code(schedules.get, self.store, sid, 1)
        self.assertEqual((err.code, err.status), ("schedule_damaged", 409))
        items = schedules.list_revisions(self.store, sid)["items"]
        self.assertEqual([(i["revision"], i["integrity"]) for i in items], [(2, "ok"), (1, "damaged")])
        case = self.store.create("Case", "maple")
        err = self.code(schedules.attach, self.service, case["id"],
                        {"base_revision": 1, "schedule_id": sid, "schedule_revision": 1})
        self.assertEqual(err.code, "schedule_damaged")
        self.assertEqual(self.store.get(case["id"]), case)

    def test_import_events_preserves_selected_order_and_leaves_donor_untouched(self):
        donor = schedules.create(self.service, {"name": "Donor", "schedule": doc(wind(1.0), wind(2.0), wind(3.0))})
        target = schedules.create(self.service, {"name": "Target", "schedule": doc(rain(5.0))})
        result = schedules.import_events(self.service, target["schedule_id"], {
            "base_revision": 1, "donor_schedule_id": donor["schedule_id"], "donor_revision": 1,
            "indices": [2, 0], "strategy": "insert", "insert_index": 0})
        self.assertEqual(result["document"], doc(wind(3.0), wind(1.0), rain(5.0)))
        self.assertEqual(result["provenance"]["donor"]["revision_id"], donor["revision_id"])
        self.assertEqual(result["provenance"]["indices"], [2, 0])
        self.assertEqual(result["provenance"]["target_parent"]["revision_id"], target["revision_id"])
        self.assertEqual(schedules.get(self.store, donor["schedule_id"]), donor)
        self.assertEqual(schedules.get(self.store, target["schedule_id"], 1), target)
        for bad in ([5], [0, 0], [], [True]):
            with self.subTest(indices=bad):
                self.code(schedules.import_events, self.service, target["schedule_id"], {
                    "base_revision": 2, "donor_schedule_id": donor["schedule_id"], "donor_revision": 1,
                    "indices": bad, "strategy": "append"})
        stale = self.code(schedules.import_events, self.service, target["schedule_id"], {
            "base_revision": 1, "donor_schedule_id": donor["schedule_id"], "donor_revision": 1,
            "indices": [1], "strategy": "append"})
        self.assertEqual(stale.status, 409)


class BindingTests(ScheduleBase):
    def test_attach_requires_valid_and_mode_compatible_exact_revision(self):
        case = self.store.create("Wind case", "maple")
        draft = schedules.create(self.service, {"name": "Draft", "schedule": doc({"kind": "wind"})})
        mixed = schedules.create(self.service, {"name": "Mixed", "schedule": doc(wind(1.0), rain(2.0))})
        windy = schedules.create(self.service, {"name": "Wind", "schedule": doc(wind(1.0), wind(2.0))})
        attach = lambda s, base=1: schedules.attach(self.service, case["id"], {
            "base_revision": base, "schedule_id": s["schedule_id"], "schedule_revision": s["revision"]})
        self.assertEqual(self.code(attach, draft).code, "schedule_invalid")
        self.assertEqual(self.code(attach, mixed).code, "schedule_mode")
        self.assertEqual(self.store.get(case["id"]), case)
        result = attach(windy)
        binding = result["case"]["schedule_binding"]
        self.assertFalse(result["execution_ready"])
        self.assertFalse(binding["execution_ready"])
        self.assertEqual(binding["revision_id"], windy["revision_id"])
        self.assertEqual(binding["schedule_sha256"], DenseSchedule.from_input(doc(wind(1.0), wind(2.0))).digest)
        self.assertEqual(result["case"]["files"], case["files"])  # no native YAML replacement
        self.assertEqual(schedules.resolve_binding(self.store, binding)[0], windy)
        self.assertEqual(self.code(attach, windy, 1).status, 409)  # stale case base

    def test_copy_to_other_library_resolves_there_and_keeps_source_intact(self):
        case = self.store.create("Case", "maple_syrup")
        s = schedules.create(self.service, {"name": "S", "schedule": doc(wind(1.0), rain(2.0))})
        bound = schedules.attach(self.service, case["id"], {"base_revision": 1, "schedule_id": s["schedule_id"],
                                                            "schedule_revision": 1})["case"]
        source = self.store
        before = schedules.list_schedules(source)
        opened = self.service.open_library({"path": str(self.root / "copy"), "create": True,
                                            "copy_case_id": case["id"], "base_revision": bound["revision"]})
        binding = opened["case"]["schedule_binding"]
        dest = self.service.store
        value, _, schedule = schedules.resolve_binding(dest, binding)
        self.assertEqual(value["document"], s["document"])
        self.assertEqual(schedule.digest, bound["schedule_binding"]["schedule_sha256"])
        self.assertEqual(binding["provenance"]["source"]["revision_id"], s["revision_id"])
        self.assertEqual(binding["provenance"]["source"]["library"], str(source.root))
        self.assertEqual(schedules.list_schedules(source), before)
        self.assertEqual(source.get(case["id"]), bound)
        # Copying again reuses the same destination record.
        self.assertEqual(schedules.copy_bound_schedule(source, dest, bound["schedule_binding"])["revision_id"],
                         binding["revision_id"])


class CaseComponentScheduleTests(ScheduleBase):
    def setUp(self):
        super().setUp()
        patch = mock.patch.object(self.service, "native_case", return_value={"valid": False, "source_identity": {},
                                  "findings": [{"severity": "error", "field": "water.yaml", "message": "Incomplete"}]})
        patch.start()
        self.addCleanup(patch.stop)
        self.schedule = schedules.create(self.service, {"name": "Donor schedule",
                                                         "schedule": doc(wind(1.0), rain(2.0), wind(3.0))})
        donor = self.store.create("Donor", "maple_syrup")
        self.donor = schedules.attach(self.service, donor["id"], {"base_revision": 1, "schedule_id":
                                      self.schedule["schedule_id"], "schedule_revision": 1})["case"]

    def preview(self, target, **extra):
        return self.service.dispatch("POST", f"/api/cases/{target['id']}/components/preview",
                                     {"base_revision": target["revision"], "donor_case_id": self.donor["id"],
                                      "donor_revision": self.donor["revision"], "components": ["schedule"], **extra})

    def test_subset_import_is_preview_only_until_apply_and_resolves_exactly(self):
        target = self.store.create("Target", "maple_syrup")
        heads = schedules.list_schedules(self.store)
        plan = self.preview(target, schedule_indices=[2, 1], schedule_strategy="replace")
        self.assertEqual(self.store.get(target["id"]), target)
        self.assertEqual(schedules.get(self.store, self.schedule["schedule_id"]), self.schedule)
        self.assertEqual({h["id"]: h["revision_id"] for h in heads},
                         {h["id"]: h["revision_id"] for h in schedules.list_schedules(self.store) if h["id"] in
                          {x["id"] for x in heads}})
        applied = self.service.dispatch("POST", f"/api/cases/{target['id']}/components/apply",
                                        {"preview_id": plan["preview_id"]})
        value, _, _ = schedules.resolve_binding(self.store, applied["schedule_binding"])
        self.assertEqual(value["document"], doc(wind(3.0), rain(2.0)))
        self.assertEqual(value["provenance"]["donor_schedule"]["revision_id"], self.schedule["revision_id"])
        self.assertEqual(self.store.get(self.donor["id"]), self.donor)

    def test_full_import_binds_the_donor_revision_and_mode_mismatch_refuses(self):
        target = self.store.create("Target", "maple_syrup")
        binding = schedules.import_case_schedule(self.store, target, self.donor, {"schedule_strategy": "replace"})
        self.assertEqual((binding["schedule_id"], binding["revision_id"]),
                         (self.schedule["schedule_id"], self.schedule["revision_id"]))
        wind_only = self.store.create("Wind target", "maple")
        err = self.code(schedules.import_case_schedule, self.store, wind_only, self.donor,
                        {"schedule_strategy": "replace"})
        self.assertEqual(err.code, "schedule_mode")
        count = len(schedules.list_schedules(self.store))
        err = self.code(schedules.import_case_schedule, self.store, wind_only, self.donor,
                        {"schedule_indices": [1, 0], "schedule_strategy": "replace"})
        self.assertEqual(err.code, "schedule_mode")
        self.assertEqual(len(schedules.list_schedules(self.store)), count)  # no derived record left behind
        ok = schedules.import_case_schedule(self.store, wind_only, self.donor,
                                            {"schedule_indices": [0, 2], "schedule_strategy": "replace"})
        self.assertEqual(schedules.resolve_binding(self.store, ok)[0]["document"], doc(wind(1.0), wind(3.0)))
        missing = self.code(schedules.import_case_schedule, self.store, target, wind_only, {"schedule_strategy": "replace"})
        self.assertEqual(missing.code, "schedule_missing")


if __name__ == "__main__":
    unittest.main()
