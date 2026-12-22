"""GUI punch list A: display units, native default metadata, wind labels.

Pure tests use small stand-in modules to check the metadata adapters' drift
handling. Native-backed tests read the committed MAPLE/SYRUP snapshots
exactly as the GUI does and skip (not pass) when they are unavailable. The
browser-side decimal shift is executed from the real app.js with node when
node is installed (skipped otherwise); browser interaction evidence is a
separate Root check.
"""
from pathlib import Path
import dataclasses
import enum
import importlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import types
import unittest
from unittest import mock

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from masy.gui import native_child
from masy.gui.documents import parse, render_edits, template
from masy.gui.service import Service

ROOTS = {"maple": os.environ.get("MSL_TEST_MAPLE_ROOT", "/home/okin/MAPLE"), "syrup": os.environ.get("MSL_TEST_SYRUP_ROOT", "/home/okin/SYRUP"), "leaf": os.environ.get("MSL_TEST_LEAF_ROOT", "/home/okin/LEAF")}
STATIC = Path(__file__).resolve().parents[1] / "src" / "masy" / "gui" / "static"


class _Dim(str, enum.Enum):
    LENGTH = "length"
    DENSITY = "density"


@dataclasses.dataclass(frozen=True)
class _Unit:
    symbol: str
    field_suffix: str


@dataclasses.dataclass(frozen=True)
class _GrainClass:
    class_id: str
    diameter_m: float = dataclasses.field(metadata={"dimension": _Dim.LENGTH})
    particle_density_kg_m3: float = dataclasses.field(metadata={"dimension": _Dim.DENSITY})
    is_aggregate: bool = False
    diameter_min_m: float | None = dataclasses.field(default=None, metadata={"dimension": _Dim.LENGTH})
    diameter_max_m: float | None = dataclasses.field(default=None, metadata={"dimension": _Dim.LENGTH})


def _fake_import(modules):
    real = importlib.import_module

    def fake(name, *a, **k):
        if name in modules:
            return modules[name]
        return real(name, *a, **k)
    return fake


class DisplayUnitMetadataTests(unittest.TestCase):
    def modules(self, length_symbol="m"):
        units = types.SimpleNamespace(CANONICAL_UNITS={_Dim.LENGTH: _Unit(length_symbol, "_m"), _Dim.DENSITY: _Unit("kg/m3", "_kg_m3")})
        grain = types.SimpleNamespace(GrainClass=_GrainClass)
        return {"maple.core.units": units, "maple.core.parameters.grain_classes": grain}

    def test_diameters_map_to_micrometres_only_when_native_unit_is_metres(self):
        with mock.patch("importlib.import_module", side_effect=_fake_import(self.modules())):
            entries, gaps = native_child.display_units()
        self.assertEqual(gaps, [])
        self.assertEqual({e["field"] for e in entries}, {"diameter_m", "diameter_min_m", "diameter_max_m"})
        for e in entries:
            self.assertEqual((e["file"], e["path"], e["native_unit"], e["display_unit"], e["decimal_shift"]),
                             ("case.yaml", "grain_classes[]", "m", "µm", 6))
            self.assertEqual(e["dimension"], "length")
        # Density and other columns are never mapped.
        self.assertNotIn("particle_density_kg_m3", {e["field"] for e in entries})

    def test_drifted_native_unit_is_a_gap_not_a_conversion(self):
        with mock.patch("importlib.import_module", side_effect=_fake_import(self.modules("mm"))):
            entries, gaps = native_child.display_units()
        self.assertEqual(entries, [])
        self.assertEqual(len(gaps), 3)
        self.assertTrue(all("not offered" in g["reason"] for g in gaps))

    def test_missing_dimension_metadata_is_a_gap(self):
        @dataclasses.dataclass(frozen=True)
        class Bare:
            class_id: str
            diameter_m: float = 0.0
            diameter_min_m: float | None = None
            diameter_max_m: float | None = None
        mods = self.modules()
        mods["maple.core.parameters.grain_classes"] = types.SimpleNamespace(GrainClass=Bare)
        with mock.patch("importlib.import_module", side_effect=_fake_import(mods)):
            entries, gaps = native_child.display_units()
        self.assertEqual(entries, [])
        self.assertTrue(all("dimension" in g["reason"] for g in gaps))


class WindMetadataTests(unittest.TestCase):
    def modules(self, *, ds_modes=("prescribed", "aerodynamic", "reduced"), resolver_default="detachment_transport_deposition"):
        @dataclasses.dataclass(frozen=True)
        class APMSpec:
            mode: str = "detachment_transport_deposition"

        @dataclasses.dataclass(frozen=True)
        class Flags:
            requested_mode: str
            rebound: bool

        @dataclasses.dataclass(frozen=True)
        class DSSpec:
            mode: str = "prescribed"
        apm = types.SimpleNamespace(
            _VALID_MODES=frozenset({"detachment_transport_deposition", "coupled_saltation"}), AeolianProcessModeSpec=APMSpec,
            resolve_aeolian_process_mode=lambda raw: APMSpec(mode=raw.get("mode", resolver_default)),
            resolve_process_mode_flags=lambda spec: Flags(spec.mode, spec.mode == "coupled_saltation"))
        ds = types.SimpleNamespace(_VALID_MODES=frozenset(ds_modes), DetachmentSourceSpec=DSSpec,
                                   resolve_detachment_source=lambda raw: DSSpec(mode=raw.get("mode", "prescribed")))
        return {"maple.core.parameters.aeolian_process_mode": apm, "maple.core.parameters.detachment_source": ds}

    def test_defaults_flags_and_rule_read_from_native(self):
        with mock.patch("importlib.import_module", side_effect=_fake_import(self.modules())):
            wind, gaps = native_child.wind_metadata()
        self.assertEqual(gaps, [])
        self.assertEqual(wind["defaults"], {"aeolian_process_mode.mode": "detachment_transport_deposition", "detachment_source.mode": "prescribed"})
        self.assertEqual(set(wind["process_mode_flags"]), {"detachment_transport_deposition", "coupled_saltation"})
        self.assertIs(wind["process_mode_flags"]["coupled_saltation"]["rebound"], True)
        rule = wind["rules"][0]
        self.assertEqual(rule["when"], {"path": "detachment_source.mode", "value": "reduced"})
        self.assertEqual(rule["requires"], {"path": "aeolian_process_mode.mode", "value": "detachment_transport_deposition"})

    def test_drifted_rule_value_is_dropped_with_gap(self):
        with mock.patch("importlib.import_module", side_effect=_fake_import(self.modules(ds_modes=("prescribed", "aerodynamic")))):
            wind, gaps = native_child.wind_metadata()
        self.assertEqual(wind["rules"], [])
        self.assertTrue(any("absent from the live native choices" in g["reason"] for g in gaps))

    def test_resolver_default_wins_and_disagreement_is_reported(self):
        with mock.patch("importlib.import_module", side_effect=_fake_import(self.modules(resolver_default="coupled_saltation"))):
            wind, gaps = native_child.wind_metadata()
        self.assertEqual(wind["defaults"]["aeolian_process_mode.mode"], "coupled_saltation")
        self.assertTrue(any("differs from resolver default" in g["reason"] for g in gaps))


class SyrupModeRuleTests(unittest.TestCase):
    SIGNATURE = ["depth_edges_m", "theta_residual", "diffusivity_m2_s", "diffusion_mode",
                 "interface_conductivity_m_s", "diffusion_coefficient"]

    def test_rules_accepted_when_names_and_modes_match(self):
        rules, reason = native_child.syrup_mode_rules(self.SIGNATURE, ("constant", "tietjen_donor_depth"))
        self.assertIsNone(reason)
        self.assertEqual(rules["modes"]["constant"]["requires"], ["diffusivity_m2_s"])
        self.assertIn("diffusivity_m2_s", rules["modes"]["tietjen_donor_depth"]["refuses"])

    def test_mode_or_name_drift_drops_rules(self):
        self.assertIsNone(native_child.syrup_mode_rules(self.SIGNATURE, ("constant", "new_mode"))[0])
        self.assertIsNone(native_child.syrup_mode_rules([n for n in self.SIGNATURE if n != "diffusion_coefficient"],
                                                        ("constant", "tietjen_donor_depth"))[0])


class NativeUnitPreservationTests(unittest.TestCase):
    """Backend half of the µm control: the browser sends the number parsed
    from the shifted decimal text; storage keeps native metres exactly and
    unedited documents keep their exact bytes."""

    def test_metre_value_and_unedited_documents_preserved(self):
        files = template("Units", "msl")
        # 100 µm changes the existing 250 µm value, preserving native metres.
        out = render_edits(files, [{"file": "case.yaml", "path": ["grain_classes", 0, "diameter_m"],
                                    "value": float("0.0001"), "expect": 0.00025}], 2_097_152)
        doc = parse(out["case.yaml"])
        self.assertEqual(doc["grain_classes"][0]["diameter_m"], 0.0001)
        self.assertEqual(yaml.safe_load(out["case.yaml"])["grain_classes"][0]["diameter_m"], 0.0001)
        for name in files:
            if name != "case.yaml":
                self.assertEqual(out[name], files[name])
        # Other numeric columns are untouched in their native units.
        self.assertEqual(doc["grain_classes"][0]["particle_density_kg_m3"], 2650.0)

    def test_new_case_template_starts_with_reduced_transport(self):
        # New-case defaults are explicitly selected by the GUI; this does not
        # select a fitted C/u*it closure or rewrite existing saved cases.
        model = parse(template("Wind", "maple")["model.yaml"])
        self.assertEqual(model["aeolian_process_mode"]["mode"], "detachment_transport_deposition")
        self.assertEqual(model["detachment_source"]["mode"], "aerodynamic")
        self.assertGreater(model["aerodynamic_detachment"]["reference_rate_kg_m2_s"], 0)
        self.assertIn("sand", model["particle_transport"]["hop_distance_by_class"])


class ClientDecimalShiftTests(unittest.TestCase):
    """Executes the actual shiftDecimal from app.js (node), not a copy."""

    def test_exact_decimal_shift_round_trip(self):
        node = os.environ.get("MSL_TEST_NODE") or shutil.which("node")
        if not node:
            self.skipTest("node not installed; browser checks cover this path")
        text = (STATIC / "app.js").read_text()
        start = text.index("  function shiftDecimal(text, places) {")
        end = text.index("  // GUI display unit for a native field", start)
        cases = [["0.00025", 6], ["250", -6], ["2.5e-4", 6], ["1", 6], ["0.0000625", 6], ["62.5", -6],
                 ["-0.00025", 6], ["0", 6], ["1e-300", 6], ["abc", 6], ["1.", 6],
                 ["0.12345678901234567", 2], ["12.345678901234567", -2]]
        script = text[start:end] + f"\nconsole.log(JSON.stringify({json.dumps(cases)}.map(([t, p]) => shiftDecimal(t, p))));\n"
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "shift.js"
            path.write_text(script)
            result = subprocess.run([node, str(path)], capture_output=True, text=True, timeout=30)
        self.assertEqual(result.returncode, 0, result.stderr)
        got = json.loads(result.stdout)
        self.assertEqual(got, ["250", "0.00025", "250", "1000000", "62.5", "0.0000625", "-250", "0", "1e-294", None, "1000000",
                               "12.345678901234567", "0.12345678901234567"])
        # Each displayed µm value, shifted back, parses to the identical stored float.
        for stored, shown in ((0.00025, got[0]), (0.0000625, got[4])):
            self.assertEqual(float(subprocess.run([node, "-e", text[start:end] + f"\nconsole.log(shiftDecimal({json.dumps(shown)}, -6));"],
                                                  capture_output=True, text=True, timeout=30).stdout.strip()), stored)


class NativePunchlistMetadataTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.service = Service(Path(self.temp.name) / "library", ROOTS, [self.temp.name])

    def native(self):
        result = self.service.metadata()
        if not result["available"]:
            self.skipTest(f"native MAPLE snapshot unavailable: {result['reason']}")
        path = self.service.native.snapshot("maple")["path"]
        from _gui_native_imports import snapshot_imports
        snapshot_imports(self, path)
        return result

    def test_display_units_and_wind_defaults_match_committed_maple(self):
        result = self.native()
        try:
            units = importlib.import_module("maple.core.units")
            gc = importlib.import_module("maple.core.parameters.grain_classes")
            apm = importlib.import_module("maple.core.parameters.aeolian_process_mode")
            ds = importlib.import_module("maple.core.parameters.detachment_source")
        except Exception as exc:  # pragma: no cover - environment dependent
            self.skipTest(f"cannot import native snapshot here: {exc}")
        fields = {f.name: f for f in dataclasses.fields(gc.GrainClass)}
        mapped = {e["field"]: e for e in result["display_units"]}
        self.assertEqual(set(mapped), {"diameter_m", "diameter_min_m", "diameter_max_m"})
        for name, entry in mapped.items():
            self.assertEqual(entry["native_unit"], units.CANONICAL_UNITS[fields[name].metadata["dimension"]].symbol)
        self.assertNotIn("particle_density_kg_m3", mapped)
        wind = result["wind"]
        self.assertEqual(wind["defaults"]["aeolian_process_mode.mode"], apm.resolve_aeolian_process_mode({}).mode)
        self.assertEqual(wind["defaults"]["detachment_source.mode"], ds.resolve_detachment_source({}).mode)
        self.assertEqual(set(wind["process_mode_flags"]), set(apm._VALID_MODES))
        for mode, flags in wind["process_mode_flags"].items():
            self.assertEqual(flags, dataclasses.asdict(apm.resolve_process_mode_flags(apm.AeolianProcessModeSpec(mode=mode))))
        schemas = {(s["file"], s["path"]): s for s in result["schemas"]}
        self.assertEqual(schemas[("model.yaml", "aeolian_process_mode")]["fields"][0]["default"], apm.AeolianProcessModeSpec().mode)
        self.assertEqual(schemas[("model.yaml", "detachment_source")]["fields"][0]["default"], ds.DetachmentSourceSpec().mode)

    def test_syrup_mode_rules_match_native_modes(self):
        result = self.native()
        syrup = result.get("syrup_soil_layers")
        if not syrup:
            self.skipTest("SYRUP snapshot unavailable")
        try:
            path = self.service.native.snapshot("syrup")["path"]
        except Exception as exc:  # pragma: no cover - environment dependent
            self.skipTest(f"SYRUP snapshot unavailable: {exc}")
        from _gui_native_imports import snapshot_imports
        snapshot_imports(self, path)
        try:
            ss = importlib.import_module("maple_syrup.subsurface")
        except Exception as exc:  # pragma: no cover - environment dependent
            self.skipTest(f"cannot import SYRUP snapshot here: {exc}")
        self.assertEqual(set(syrup["mode_rules"]["modes"]), set(ss.DIFFUSION_MODES))
        params = {p["name"]: p for p in syrup["parameters"]}
        # Required scientific inputs carry no invented default.
        for name in ("depth_edges_m", "theta_residual", "theta_field_capacity", "theta_saturation", "theta_evaporation_stress"):
            self.assertTrue(params[name]["required"], name)
            self.assertNotIn("default", params[name])


if __name__ == "__main__":
    unittest.main()
