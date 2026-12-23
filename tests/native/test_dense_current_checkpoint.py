"""Current, source-bound CPU codec checks using genuine small native objects.

No transport or production continuation is launched here. The restored boundary
is intentionally passive; these tests do not grant it production run authority.
"""
import contextvars
import dataclasses
import hashlib
import importlib
import os
import threading
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import fixture_dense_alternation as f
import numpy as np
import pytest
from maple.aeolian.scheduler import physical_checkpoint as cp
from maple_syrup import native_case_profile as ncp

from masy import dense_checkpoint as bridge
from masy import dense_current_checkpoint as current
from masy import dense_original_inputs as oi
from masy import dense_runner as dr


@pytest.fixture(scope="module")
def source_profile():
    target = os.environ.get("SYRUP_TEST_MAPLE_20261222_BUNDLE")
    if not target:
        pytest.skip("explicit immutable current MAPLE bundle required")
    return ncp.verify_source_profile(target, profile=current.SOURCE_PROFILE_NAME,
                                    expected_syrup_digest=current.SYRUP_PACKAGE_DIGEST)


def reference(path, fmt, identity):
    return {"format": fmt, "relative_path": path.name,
            "manifest_file_sha256": hashlib.sha256(
                (path / ("manifest.json" if fmt == oi.SCHEMA else "checkpoint.json")).read_bytes()
            ).hexdigest(), "identity": identity}


def native_runner():
    bed = f.build_bed()
    return f.make_runner(bed, f.schedule(f.wind(), f.rain(), f.wind()))


def test_current_roundtrip_preserves_native_state_and_passive_clocks(source_profile, tmp_path):
    runner = native_runner()
    env = hashlib.sha256(b"source-only synthetic CPU codec qualification").hexdigest()
    with current.current_checkpoint_scope(source_profile) as scope:
        sources = scope.source_identity
        original = scope.capture_original_inputs(runner, source_identity=sources)
        original_seal = scope.save_original_inputs(tmp_path / "original", original)
        oref = reference(tmp_path / "original", oi.SCHEMA, original.content_sha256)
        loaded = scope.load_original_inputs(tmp_path / "original",
            expected_manifest_sha256=original_seal, expected_source_identity=sources)
        assert loaded.content_sha256 == original.content_sha256
        assert loaded.wind.config.geometry is loaded.capsule.context.geometry
        assert loaded.capsule.context.fixed_base is None
        caller = {"schema": "masy.dense_runner_boundary_native.v1", "source_identity": sources,
                  "environment_sha256": env, "static_sha256": runner.static_sha256}
        packed = scope.pack_boundary_physical(runner._bed, runner._pool, runner._wind.config,
            caller, inputs=original.capsule, max_bytes=64 << 20)
        cp.save_exact_physical_checkpoint(tmp_path / "genesis", packed.physical,
            runner._wind.config, packed.identity, max_bytes=64 << 20)
        pref = reference(tmp_path / "genesis", cp.SCHEMA, packed.identity)
        restored = scope.load_boundary_physical(tmp_path / "genesis", loaded.wind.config,
            packed.identity, inputs=loaded.capsule, max_bytes=64 << 20)
        assert restored.bed.identity_sha256() == runner._bed.identity_sha256()
        assert not np.shares_memory(restored.bed.state.voxel_column.mass_kg,
                                   runner._bed.state.voxel_column.mass_kg)
        seal = scope.save_passive_boundary(tmp_path / "boundary", runner, artifact_root=tmp_path,
            originals=oref, genesis=pref, physical=pref, source_identity=sources,
            environment_sha256=env)
        forbidden = AssertionError("passive load launched a constructor or transport")
        with (mock.patch.object(dr.DenseRunner, "__init__", side_effect=forbidden),
              mock.patch.object(dr, "_advance_wind_block", side_effect=forbidden),
              mock.patch.object(dr, "_complete_event", side_effect=forbidden)):
            prepared = scope.prepare_passive_boundary(tmp_path / "boundary", artifact_root=tmp_path,
                expected_manifest_sha256=seal, expected_source_identity=sources,
                expected_environment_sha256=env)
        owner = prepared._PreparedBoundary__owner  # test inspection only, no public continuation
        assert owner.accepted.as_record() == runner.accepted.as_record()
        assert owner.ledger_record() == runner.ledger_record()
        assert owner.receipts == []
        assert owner._wind.config.geometry is owner._bed.context.geometry
        assert not hasattr(prepared, "step") and not hasattr(prepared, "owner")
        np.testing.assert_array_equal(owner._bed.state.voxel_column.mass_kg,
                                      runner._bed.state.voxel_column.mass_kg)
        assert not owner._bed.state.voxel_column.mass_kg.flags.writeable


def test_historical_layout_and_raw_calls_stay_closed(source_profile):
    original_rows = oi._TYPES
    with pytest.raises(oi.OriginalInputsError, match="native_schema_changed"):
        oi._registry()
    assert bridge._context_fields() == bridge._CONTEXT
    with current.current_checkpoint_scope(source_profile):
        with pytest.raises(oi.OriginalInputsError, match="out_of_scope_call"):
            oi._registry()
        with pytest.raises(oi.OriginalInputsError, match="out_of_scope_call"):
            bridge._context_fields()
    assert oi._TYPES is original_rows
    assert bridge._context_fields() == bridge._CONTEXT


@pytest.mark.parametrize("key", ["maple", "syrup", "masy"])
def test_wrong_record_source_refuses_before_capture(source_profile, key):
    with current.current_checkpoint_scope(source_profile) as scope:
        sources = scope.source_identity
        sources[key] = "0" * 64
        with (mock.patch.object(oi, "capture_original_inputs", side_effect=AssertionError("capture called")),
              pytest.raises(oi.OriginalInputsError, match="source_identity")):
            scope.capture_original_inputs(None, source_identity=sources)


def test_scope_lifecycle_thread_and_exception_cleanup(source_profile):
    scope = current.current_checkpoint_scope(source_profile)
    with pytest.raises(oi.OriginalInputsError, match="out_of_scope_call"):
        _ = scope.source_identity
    with pytest.raises(RuntimeError, match="synthetic failure"), scope:
        with (pytest.raises(oi.OriginalInputsError, match="scope_nested"),
              current.current_checkpoint_scope(source_profile)):
            pass
        failures = []
        def foreign_thread():
            try:
                _ = scope.source_identity
            except oi.OriginalInputsError as exc:
                failures.append(str(exc))
        thread = threading.Thread(target=foreign_thread)
        thread.start()
        thread.join(timeout=5)
        assert not thread.is_alive() and len(failures) == 1
        raise RuntimeError("synthetic failure")
    assert current._STATE.get() is None
    with pytest.raises(oi.OriginalInputsError, match="scope_reuse"), scope:
        pass
    with current.current_checkpoint_scope(source_profile) as fresh:
        assert fresh.source_identity["maple"] == current.MAPLE_PACKAGE_DIGEST


def test_unsealed_or_cuda_profile_refuses(source_profile):
    with (pytest.raises(oi.OriginalInputsError, match="source_profile"),
          current.current_checkpoint_scope(SimpleNamespace())):
        pass
    cuda = ncp.verify_source_profile(source_profile.target,
        profile=ncp.PLANAR_TERRAIN_CUDA_PROFILE_NAME,
        expected_syrup_digest=current.SYRUP_PACKAGE_DIGEST)
    with pytest.raises(oi.OriginalInputsError, match="source_profile"), current.current_checkpoint_scope(cuda):
        pass


def test_same_name_rebinding_and_changed_constructor_refuse(source_profile):
    runner = native_runner()
    with current.current_checkpoint_scope(source_profile) as scope:
        original = scope.capture_original_inputs(runner, source_identity=scope.source_identity)
        module = importlib.import_module("maple.core.parameters.geometry")
        impostor = dataclasses.make_dataclass("GeometrySpec", [field.name for field in dataclasses.fields(module.GeometrySpec)])
        impostor.__module__ = module.__name__
        with (mock.patch.object(module, "GeometrySpec", impostor),
              pytest.raises(oi.OriginalInputsError, match="type_refused")):
            scope.validate_original_inputs(original)
        scheduler = type(runner._wind.config)
        with (mock.patch.object(scheduler, "__post_init__", lambda self: None),
              pytest.raises(oi.OriginalInputsError, match="type_refused")):
            scope.validate_original_inputs(original)
        scope.validate_original_inputs(original)


def test_unqualified_route_and_wrapper_source_changes_refuse(source_profile):
    runner = native_runner()
    with current.current_checkpoint_scope(source_profile) as scope:
        sources = scope.source_identity
        config = runner._wind.config
        object.__setattr__(config, "external_water_carry_enabled", True)  # test-only invalid input
        try:
            with pytest.raises(oi.OriginalInputsError, match="profile_unsupported"):
                scope.capture_original_inputs(runner, source_identity=sources)
        finally:
            object.__setattr__(config, "external_water_carry_enabled", False)
        from maple_syrup import provenance
        digest = provenance.source_tree_digest
        def changed(root, **kwargs):
            if Path(root) == scope._state.masy_root:
                return SimpleNamespace(digest_sha256="f" * 64)
            return digest(root, **kwargs)
        with (mock.patch.object(provenance, "source_tree_digest", changed),
              pytest.raises(oi.OriginalInputsError, match="source_profile")):
            _ = scope.source_identity


def test_failed_source_recheck_keeps_original_error_and_artifact_evidence(source_profile, tmp_path):
    with current.current_checkpoint_scope(source_profile) as scope:
        original_error = ValueError("synthetic original write failure")
        def failed_write():
            (tmp_path / "incomplete-evidence").write_text("synthetic marker, not a checkpoint")
            raise original_error
        changed = oi.OriginalInputsError("source_profile", "synthetic source changed")
        with (mock.patch.object(current, "_recheck", side_effect=[None, changed]),
              pytest.raises(oi.OriginalInputsError, match="publication status may be uncertain") as result):
            scope._run(failed_write)  # test-only injection of a failing operation
        assert result.value.__cause__ is original_error
        assert (tmp_path / "incomplete-evidence").is_file()
        assert scope._state.operation is False
        assert scope.source_identity["maple"] == current.MAPLE_PACKAGE_DIGEST


def test_wrong_context_exit_preserves_owner_and_leaked_context_fails_closed(source_profile):
    scope = current.current_checkpoint_scope(source_profile)
    with scope:
        leaked = contextvars.copy_context()
        with pytest.raises(oi.OriginalInputsError, match="scope_invalid"):
            leaked.run(scope.__exit__, None, None, None)
        assert scope._state.active is True
        failures = []
        def foreign_exit():
            try:
                scope.__exit__(None, None, None)
            except oi.OriginalInputsError as exc:
                failures.append(str(exc))
        thread = threading.Thread(target=foreign_exit)
        thread.start()
        thread.join(timeout=5)
        assert not thread.is_alive() and len(failures) == 1
        assert scope.source_identity["maple"] == current.MAPLE_PACKAGE_DIGEST
    with pytest.raises(oi.OriginalInputsError, match="scope_invalid"):
        leaked.run(oi._registry)


def test_interrupt_keeps_its_type_when_postcheck_also_fails(source_profile):
    with current.current_checkpoint_scope(source_profile) as scope:
        interrupted = KeyboardInterrupt("synthetic user interrupt")
        def interrupt():
            raise interrupted
        changed = oi.OriginalInputsError("source_profile", "synthetic source changed")
        with (mock.patch.object(current, "_recheck", side_effect=[None, changed]),
              pytest.raises(KeyboardInterrupt) as result):
            scope._run(interrupt)
        assert result.value is interrupted and result.value.__cause__ is changed
        assert any('publication status may be uncertain' in note for note in result.value.__notes__)
        assert scope._state.operation is False
