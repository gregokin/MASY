"""Legacy omitted-policy bindings stay truthful under a new native default."""
import copy
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import zipfile

import yaml

from masy.gui.service import Service
from test_gui_activation_coupling import caps


class LegacyBindingTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.service = Service(self.root / "original", {"maple": "/missing-maple", "syrup": "/missing-syrup", "leaf": "/missing-leaf"})
        def native(operation, **kwargs):
            if operation == "capabilities":
                return caps()
            return dict(valid=True, execution_ready=False, findings=[], source_identity={})
        mocked = patch.object(self.service.native, "call", side_effect=native)
        mocked.start()
        self.addCleanup(mocked.stop)
        case = self.service.store.create("Legacy manual", "maple")
        self.record = self.service.add_parameters(dict(name="Historical impact", coefficient_c="3", impact_threshold_m_s=".2", activation_policy="impact_only"))
        case = self.service.apply_parameters(case["id"], dict(base_revision=case["revision"], parameter_set_id=self.record["id"]))
        # Simulate an older GUI revision that retained the reference after
        # removing the policy field, when omission still meant impact_only.
        doc = yaml.safe_load(case["files"]["model.yaml"])
        del doc["reduced_detachment"]["activation_policy"]
        case["files"]["model.yaml"] = yaml.safe_dump(doc)
        self.case = self.service.store.save(case, case["revision"])
        self.original = copy.deepcopy(self.case)

    def test_validation_flags_stale_reference_without_rewriting_case(self):
        checked = self.service.native_case("validate", self.case)
        self.assertFalse(checked["valid"])
        self.assertTrue(any("manual reference is stale" in f["message"] for f in checked["findings"]))
        self.assertEqual(self.service.store.get(self.case["id"]), self.original)

    def test_export_labels_history_instead_of_claiming_current_parameters(self):
        raw = self.service.export(self.case["id"])
        with zipfile.ZipFile(io.BytesIO(raw)) as archive:
            provenance = json.loads(archive.read("msl_case.json"))
            self.assertNotIn("parameters", provenance)
            self.assertEqual(provenance["stale_parameter_binding"]["record"], self.record)
            self.assertEqual(archive.read("model.yaml").decode(), self.original["files"]["model.yaml"])
        self.assertEqual(self.service.store.get(self.case["id"]), self.original)

    def test_duplicate_and_variant_keep_reference_only_in_history(self):
        duplicate = self.service.dispatch("POST", f"/api/cases/{self.case['id']}/duplicate", {})
        variant = self.service.variant(self.case["id"], self.case["revision"], {})
        for result in (duplicate, variant):
            self.assertIsNone(result["parameter_set_id"])
            self.assertEqual(result["parent"]["lineage"]["parent_parameter_set_id"], self.record["id"])
            self.assertEqual(result["files"], self.original["files"])
        self.assertEqual(self.service.store.get(self.case["id"]), self.original)

    def test_library_copy_retains_reported_history_and_original(self):
        source = self.service.store
        opened = self.service.open_library(dict(path=str(self.root / "copy"), create=True,
            copy_case_id=self.case["id"], base_revision=self.case["revision"]))
        result = opened["case"]
        self.assertIsNone(result["parameter_set_id"])
        self.assertEqual(result["parent"]["lineage"]["parent_parameter_set_id"], self.record["id"])
        self.assertEqual(self.service.store.get_record("parameters", self.record["id"]), self.record)
        self.assertEqual(source.get(self.case["id"]), self.original)

    def test_status_and_explicit_reattach_resolve_without_migrating_old_revision(self):
        status = self.service.dispatch("GET", f"/api/cases/{self.case['id']}/parameter-binding", {})
        self.assertFalse(status["consistent"])
        self.assertEqual(status["effective_case_activation_policy"], "block_initiation_continuation")
        fixed = self.service.apply_parameters(self.case["id"], dict(base_revision=self.case["revision"], parameter_set_id=self.record["id"]))
        self.assertTrue(self.service.parameter_binding_status(fixed)["consistent"])
        self.assertEqual(self.service.store.get(self.case["id"], self.original["revision"]), self.original)
