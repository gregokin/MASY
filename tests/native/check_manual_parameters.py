"""Opt-in actual native parameter/provenance checks, without transport or devices.

Load the composed MAPLE bundle and MASY source on sys.path, set the explicit
MASY_MANUAL_SYNTHETIC_CASE. Synthetic calibrated evidence below tests identity,
never claims measured calibration or scientific applicability.
"""
import copy
import dataclasses
import json
import os
from pathlib import Path
from types import SimpleNamespace
import pytest
import numpy as np
from masy import paired_manual_wind as wind
from masy import daily_wind as dw
from masy import dense_wind_profile as dwp
from maple.core.parameters import resolve_config, validate_config
from maple.core.parameters.reduced_detachment import resolve_reduced_detachment
from maple.aeolian.scheduler.accounting import zero_block_accounting
from maple.experiment.schema import resolve_case_package


@pytest.fixture
def config():
    return resolve_case_package(Path(os.environ["MASY_MANUAL_SYNTHETIC_CASE"])).config


def calibrated(config):
    g = config.grain_classes.classes[0]
    block = dict(parameter_source="calibration", calibration_id="synthetic-manual-identity-NOT-MEASURED",
        calibration_schema="synthetic-test-v1", coefficient_c=3., impact_threshold_m_s=.2,
        coefficient_c_range="unknown", impact_threshold_bracket_m_s="unknown", valid_shear_velocity_range_m_s=[.4, 1.],
        calibrated_air_density_kg_m3=config.fluid_threshold.air_density_kg_m3,
        calibrated_gravity_m_s2=config.fluid_threshold.gravity_m_s2,
        calibrated_grains=[dict(class_id=g.class_id, diameter_m=g.diameter_m,
            particle_density_kg_m3=g.particle_density_kg_m3, mass_fraction=1.)])
    return dataclasses.replace(config, reduced_detachment=resolve_reduced_detachment(block))


def test_native_signature_and_configuration_hash_cover_source_and_values(config):
    original = wind.parameter_identity(config)
    other = calibrated(config)
    assert original != wind.parameter_identity(other)
    assert dw._sha(dw._canonical(np, config, "config")) != dw._sha(dw._canonical(np, other, "config"))
    for changes in ({"coefficient_c":4.}, {"impact_threshold_m_s":.3}, {"parent_calibration_reference":"history only"}):
        changed = dataclasses.replace(config, reduced_detachment=dataclasses.replace(config.reduced_detachment, **changes))
        assert wind.parameter_identity(changed) != original
    with pytest.raises(dw.DailyWindError, match="requires detachment_source"):
        wind.parameter_identity(dataclasses.replace(config, detachment_source=dataclasses.replace(config.detachment_source, mode="aerodynamic")))


def test_manual_cannot_claim_the_historical_calibration_declaration(config):
    for status in (dwp.REVIEWED_USER_CALIBRATION, dwp.SYNTHETIC_TEST_FIXTURE):
        with pytest.raises(dwp.ProductionProfileError, match="does not admit manual"):
            dwp._check_profile_rules(SimpleNamespace(ModelConfig=type(config), validate_config=validate_config),
                dwp.DenseProductionWindProfile(config, status, "synthetic test"), ())


def test_receipt_uses_native_unassessed_label_and_authoritative_model_hash(config):
    executor = object.__new__(wind.ManualSequentialWindExecutor)
    executor._admission = SimpleNamespace(files=(("model.yaml","/not-read","a"*64,1),), case_identity_sha256="b"*64)
    accounting = zero_block_accounting(1, np.zeros(1), 1)
    result = executor._receipt_metadata(config, accounting)["reduced_source_evidence"]
    assert result["parameter_source"] == "manual" and result["calibration_applicability"] == "not_assessed_user_prescribed"
    assert result["coefficient_c"] == 3. and result["impact_threshold_m_s"] == .2
    assert result["calibration_id"] is None and result["out_of_envelope_policy"] is None
    assert result["parameter_file_sha256"] == "a"*64 and result["case_identity_sha256"] == "b"*64
    assert result["resolved_config_sha256"] is None
    result = executor._receipt_metadata(calibrated(config), accounting)["reduced_source_evidence"]
    assert result["parameter_source"] == "calibration" and result["calibration_applicability"] == "enforced_by_validity_checks"


def test_changed_native_signature_refuses_before_checkpoint_loader(config, monkeypatch):
    from masy import paired_restart
    from maple_syrup import floating_boundary_checkpoint_cuda as native
    calls = []
    def forbidden(*args, **kwargs):
        calls.append(True)
        raise AssertionError("native restoration must not begin")
    monkeypatch.setattr(native, "load_accepted_boundary_checkpoint_cuda", forbidden)
    a, b = wind.parameter_identity(config), wind.parameter_identity(calibrated(config))
    variants = [wind.parameter_identity(dataclasses.replace(config,
        reduced_detachment=dataclasses.replace(config.reduced_detachment, **changes)))
        for changes in ({"coefficient_c": 4.}, {"impact_threshold_m_s": .3})]
    for saved, selected in [(a, value) for value in [b, *variants]] + [(b, a)]:
        with pytest.raises(paired_restart.RestartError, match="identity differs"):
            paired_restart.restore_restart(SimpleNamespace(restart_identity={"reduced_parameters":selected}),
                {"identity":{"reduced_parameters":saved}}, {}, "/not-read")
    assert calls == []
