"""Fresh, exact-source bare CPU codecs; no production resume or transport."""
import hashlib
import os
from types import SimpleNamespace
from unittest import mock

import fixture_dense_alternation as f
import numpy as np
import pytest
from maple.aeolian.scheduler import physical_checkpoint as cp
from maple_syrup import native_case_profile as ncp

from masy import dense_current_checkpoint as legacy
from masy import dense_grid_checkpoint as current
from masy import dense_original_inputs as oi
from masy import dense_runner as dr


@pytest.fixture(scope="module")
def profile():
    target = os.environ.get("SYRUP_CURRENT_MAPLE_BUNDLE")
    if not target:
        pytest.skip("explicit immutable current MAPLE bundle required")
    return ncp.verify_source_profile(target, profile=ncp.GRID_TERRAIN_PROFILE_NAME,
                                    expected_syrup_digest=current.SYRUP_PACKAGE_DIGEST)


def runner():
    return f.make_runner(f.build_bed(), f.schedule(f.wind(), f.rain(), f.wind()))


def reference(path, fmt, identity):
    return {"format": fmt, "relative_path": path.name,
            "manifest_file_sha256": hashlib.sha256(
                (path / ("manifest.json" if fmt == oi.SCHEMA else "checkpoint.json")).read_bytes()).hexdigest(),
            "identity": identity}


def test_grid_original_physical_and_passive_roundtrip(profile, tmp_path):
    original_runner = runner()
    environment = hashlib.sha256(b"synthetic CPU codec engineering check").hexdigest()
    with current.grid_checkpoint_scope(profile) as scope:
        sources = scope.source_identity
        assert sources["syrup"] == current.SYRUP_PACKAGE_DIGEST
        assert sources["maple"] == current.MAPLE_PACKAGE_DIGEST
        pack = scope.capture_original_inputs(original_runner, source_identity=sources)
        seal = scope.save_original_inputs(tmp_path / "original", pack)
        loaded = scope.load_original_inputs(tmp_path / "original", expected_manifest_sha256=seal,
                                            expected_source_identity=sources)
        assert loaded.content_sha256 == pack.content_sha256
        assert loaded.wind.config.geometry is loaded.capsule.context.geometry
        caller = {"schema": "masy.dense_runner_boundary_native.v1", "source_identity": sources,
                  "environment_sha256": environment, "static_sha256": original_runner.static_sha256}
        physical = scope.pack_boundary_physical(original_runner._bed, original_runner._pool,
            original_runner._wind.config, caller, inputs=pack.capsule, max_bytes=64 << 20)
        cp.save_exact_physical_checkpoint(tmp_path / "genesis", physical.physical,
            original_runner._wind.config, physical.identity, max_bytes=64 << 20)
        restored = scope.load_boundary_physical(tmp_path / "genesis", loaded.wind.config,
            physical.identity, inputs=loaded.capsule, max_bytes=64 << 20)
        assert restored.bed.identity_sha256() == original_runner._bed.identity_sha256()
        originals = reference(tmp_path / "original", oi.SCHEMA, pack.content_sha256)
        native = reference(tmp_path / "genesis", cp.SCHEMA, physical.identity)
        boundary_seal = scope.save_passive_boundary(tmp_path / "boundary", original_runner,
            artifact_root=tmp_path, originals=originals, genesis=native, physical=native,
            source_identity=sources, environment_sha256=environment)
        forbidden = AssertionError("passive restore executed constructor or transport")
        with (mock.patch.object(dr.DenseRunner, "__init__", side_effect=forbidden),
              mock.patch.object(dr, "_advance_wind_block", side_effect=forbidden)):
            prepared = scope.prepare_passive_boundary(tmp_path / "boundary", artifact_root=tmp_path,
                expected_manifest_sha256=boundary_seal, expected_source_identity=sources,
                expected_environment_sha256=environment)
        owner = prepared._PreparedBoundary__owner  # test-only inspection; no public continuation
        assert not hasattr(prepared, "step") and not hasattr(prepared, "owner")
        assert owner.accepted.as_record() == original_runner.accepted.as_record()
        assert owner.ledger_record() == original_runner.ledger_record()
        assert owner.receipts == []
        a, b = owner._bed.state.voxel_column.mass_kg, original_runner._bed.state.voxel_column.mass_kg
        np.testing.assert_array_equal(a, b)
        assert not np.shares_memory(a, b) and not a.flags.writeable


def test_prior_factory_and_unknown_contract_do_not_rebind(profile):
    assert legacy.SYRUP_PACKAGE_DIGEST == "7c3a2d6c7e6d7968a1fa3f0a9342219b6441df2e234ca4c61b6c899898dd212f"
    with pytest.raises(oi.OriginalInputsError, match="source_profile"), legacy.current_checkpoint_scope(profile):
        pass
    from masy import dense_reconciled_checkpoint as previous
    with pytest.raises(oi.OriginalInputsError, match="source_profile"), previous.reconciled_checkpoint_scope(profile):
        pass
    class Unsupported(legacy.CurrentCheckpointScope):
        _codec_profile = "arbitrary caller contract"
    with pytest.raises(oi.OriginalInputsError, match="unknown closed CPU"), Unsupported(profile):
        pass
    with pytest.raises(oi.OriginalInputsError, match="source_profile"), current.grid_checkpoint_scope(SimpleNamespace()):
        pass
    with pytest.raises(oi.OriginalInputsError, match="native_schema_changed"):
        oi._registry()


@pytest.mark.parametrize("key", ["maple", "syrup", "masy"])
def test_wrong_identity_refuses_before_any_load(profile, tmp_path, key):
    with current.grid_checkpoint_scope(profile) as scope:
        wrong = scope.source_identity
        wrong[key] = "0" * 64
        with (mock.patch.object(oi, "load_original_inputs", side_effect=AssertionError("loader called")),
              pytest.raises(oi.OriginalInputsError, match="source_identity")):
            scope.load_original_inputs(tmp_path / "not-created", expected_manifest_sha256="1" * 64,
                                        expected_source_identity=wrong)


def test_cpu_only_scope_lifecycle_and_raw_calls_remain_closed(profile):
    scope = current.grid_checkpoint_scope(profile)
    with scope:
        with pytest.raises(oi.OriginalInputsError, match="out_of_scope_call"):
            oi._registry()
        with pytest.raises(oi.OriginalInputsError, match="scope_nested"), current.grid_checkpoint_scope(profile):
            pass
    with pytest.raises(oi.OriginalInputsError, match="scope_reuse"), scope:
        pass
    cuda = ncp.verify_source_profile(profile.target, profile=ncp.GRID_TERRAIN_CUDA_PROFILE_NAME,
                                     expected_syrup_digest=current.SYRUP_PACKAGE_DIGEST)
    with pytest.raises(oi.OriginalInputsError, match="source_profile"), current.grid_checkpoint_scope(cuda):
        pass


def test_prior_record_identity_cannot_enter_new_pair(profile, tmp_path):
    from masy import dense_reconciled_checkpoint as previous
    with current.grid_checkpoint_scope(profile) as scope:
        identity = scope.source_identity
        identity.update(maple=legacy.MAPLE_PACKAGE_DIGEST, syrup=previous.SYRUP_PACKAGE_DIGEST)
        with (mock.patch.object(oi, "load_original_inputs", side_effect=AssertionError("old record decoded")),
              pytest.raises(oi.OriginalInputsError, match="source_identity")):
            scope.load_original_inputs(tmp_path / "old-record", expected_manifest_sha256="1" * 64,
                                       expected_source_identity=identity)
