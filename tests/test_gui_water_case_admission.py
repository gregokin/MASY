"""Separate native authoring validity, wind preview and water-loader eligibility."""
import base64
import os
from unittest import mock

import pytest
import yaml

from masy.gui import native_child
from masy.gui.documents import render_edits, template
from masy.gui.service import Service


@pytest.fixture
def service(tmp_path):
    roots = {name: os.environ.get("MSL_TEST_" + name.upper() + "_ROOT") for name in ("maple", "syrup", "leaf")}
    if not all(roots.values()):
        pytest.skip("explicit clean native source roots required")
    return Service(tmp_path / "library", roots)


def test_generated_water_case_reports_loader_block_without_invalidating_draft(service):
    case = service.store.create("Synthetic water inputs", "maple_syrup")
    answer = service.native_case("validate", case)
    assert answer["valid"] and answer["execution_ready"] is False
    check = answer["file_case_admission"]
    assert check["status"] == "blocked"
    assert any(f["field"] == "case.yaml.import.elevation" for f in check["findings"])
    assert all(f["blocking_for"] == ["water_case_setup"] for f in check["findings"])
    assert service.store.get(case["id"]) == case


def test_wind_only_mode_does_not_require_water_imported_terrain(service):
    case = service.store.create("Synthetic wind inputs", "maple")
    answer = service.native_case("validate", case)
    assert answer["valid"] and answer["file_case_admission"]["status"] == "inactive"


def test_imported_case_passes_preliminary_checks_and_prescribed_plants_stay_visible(service):
    files = template("Imported synthetic terrain", "maple_syrup")
    case = yaml.safe_load(files["case.yaml"])
    geometry = case["geometry"]
    nx, ny, dx = geometry["nx"], geometry["ny"], geometry["dx_m"]
    terrain = (f"ncols {nx}\nnrows {ny}\nxllcorner 0\nyllcorner 0\ncellsize {dx}\nNODATA_value -9999\n"
               + (" ".join(["0.5"] * nx) + "\n") * ny)
    assets = service.store.upload_assets([{"name": "source/elevation.asc",
        "data_base64": base64.b64encode(terrain.encode()).decode()}])
    case["topography"]["base"] = "imported"
    case["import"] = {"elevation": {"source": {"path": "source/elevation.asc", "format": "ascii_grid", "value_units": "m"}}}
    files["case.yaml"] = yaml.safe_dump(case, sort_keys=False)
    stored = service.store.create("Imported synthetic terrain", "maple_syrup", files=files, assets=assets)
    answer = service.native_case("validate", stored)
    assert answer["valid"] and answer["file_case_admission"]["status"] == "inputs_checked"
    assert answer["file_case_admission"]["execution_ready"] is False
    case["vegetation"] = yaml.safe_load(template("Prescribed native defaults", "syrup")["case.yaml"])["vegetation"]
    files = dict(files, **{"case.yaml": yaml.safe_dump(case, sort_keys=False)})
    planted = service.store.create("Prescribed synthetic inputs", "syrup", files=files, assets=assets)
    answer = service.native_case("validate", planted)
    assert answer["valid"] and answer["file_case_admission"]["status"] == "blocked", answer.get("findings")
    assert any(f["field"] == "case.yaml.vegetation" for f in answer["file_case_admission"]["findings"])
    assert service.store.get(planted["id"]) == planted


def test_periodic_ramp_keeps_real_preview_and_lists_both_loader_blockers(service):
    files = template("Synthetic ramp", "msl")
    case = yaml.safe_load(files["case.yaml"])
    case["fixed_base"] = {"planar": {"angle_deg": 2., "upslope_azimuth_deg": 0.,
                                    "elevation_at_domain_center_m": 10.}, "sediment_input": "thickness"}
    files["case.yaml"] = yaml.safe_dump(case, sort_keys=False)
    metadata = service.native.call("metadata", names=["maple", "syrup"])["planar_periodic_ramp"]
    edits = []
    for row in metadata["required_settings"]:
        old = yaml.safe_load(files.get(row["file"], "{}")) or {}
        for key in row["path"]:
            old = old.get(key) if isinstance(old, dict) else None
        edits.append({**{k: row[k] for k in ("file", "path", "value")}, "expect": old})
    files = render_edits(files, edits, 2_097_152)
    stored = service.store.create("Synthetic ramp", "msl", files=files)
    validation = service.native_case("validate", stored)
    preview = service.native_case("preview", stored)
    assert validation["valid"] and preview["available"]
    for answer in (validation, preview):
        check = answer["file_case_admission"]
        assert check["status"] == "blocked"
        assert {f["field"] for f in check["findings"]} >= {"case.yaml.import.elevation", "case.yaml.fixed_base"}
        assert any("periodic_ramp_aerodynamic_detrending" in f["message"] for f in check["findings"])
    assert service.store.get(stored["id"]) == stored
    assert not list(service.store.root.rglob("processed"))
    invalid_files = render_edits(files, [
        {"file": "slope.yaml", "path": ["regional_slope", "runtime", "aerodynamic_padding_cells"], "value": 4, "expect": None},
        {"file": "slope.yaml", "path": ["regional_slope", "runtime", "aerodynamic_padding_m"], "value": 1., "expect": None},
    ], 2_097_152)
    invalid = service.store.create("Conflicting synthetic padding", "msl", files=invalid_files)
    failed = service.native_case("preview", invalid)
    assert failed["available"] is False
    assert failed["file_case_admission"]["status"] == "blocked"
    assert any(f["field"] == "case.yaml.import.elevation" for f in failed["file_case_admission"]["findings"])


def test_unavailable_base_check_retains_actual_header_refusal(tmp_path):
    if not os.environ.get("MSL_TEST_SYRUP_ROOT"):
        pytest.skip("explicit native source roots required")
    from maple.experiment.schema import resolve_case_package
    from maple_syrup import native_case_profile as ncp
    case = tmp_path / "case"
    case.mkdir()
    for name, text in template("Header-only native refusal", "maple_syrup").items():
        (case / name).write_text(text)
    package = resolve_case_package(case)
    with mock.patch.object(ncp, "_check_resolved_fixed_base_admission", side_effect=AttributeError("synthetic unavailable API")):
        answer = native_child.water_case_admission(case, package, water_on=True)
    assert answer["status"] == "blocked" and "unavailable" in answer["reason"]
    assert any(f["field"] == "case.yaml.import.elevation" for f in answer["findings"])
    assert answer["execution_ready"] is False


def test_preliminary_profile_follows_the_verified_maple_source(tmp_path):
    from maple_syrup import native_case_profile as ncp
    if not hasattr(ncp, "GRID_TERRAIN_PROFILE_NAME"):
        pytest.skip("new exact upstream grid-current source profile required")
    case = tmp_path / "case"
    case.mkdir()
    for name, text in template("Source-bound native gate", "maple_syrup").items():
        (case / name).write_text(text)
    grid = ncp._profile_pins(ncp.GRID_TERRAIN_PROFILE_NAME)["commit"]
    previous = ncp._profile_pins(ncp.CURRENT_TERRAIN_PROFILE_NAME)["commit"]
    for commit, expected in ((grid, ncp.GRID_TERRAIN_PROFILE_NAME), (previous, ncp.CURRENT_TERRAIN_PROFILE_NAME)):
        answer = native_child.water_case_admission(case, None, water_on=True, maple_commit=commit)
        assert answer["profile"] == expected and answer["status"] == "blocked"
        assert answer["execution_ready"] is False
    unknown = native_child.water_case_admission(case, None, water_on=True, maple_commit="0" * 40)
    assert unknown["status"] == "unavailable" and unknown["execution_ready"] is False
