"""Illustrative 12-cell CPU check using the new immutable runtime's native pair."""
from pathlib import Path
import hashlib
import importlib.util
import json
import os
import sys

T = Path(__file__).resolve().parent
def require(condition, message):
    if not condition:
        raise ValueError(message)

os.environ['CUDA_VISIBLE_DEVICES'] = ''
prepared = json.loads((T/'runtime_01/prepared.json').read_text())
ref = prepared['lock']
raw = Path(ref['path']).read_bytes()
require(hashlib.sha256(raw).hexdigest() == ref['sha256'], 'probe source lock changed')
lock = json.loads(raw)
sys.path.insert(0, str(Path(lock['objects']['masy']['path'])/'source/src'))
from masy import triplet_terrain_runtime as runtime
runtime.verify(ref['path'], expected_sha256=ref['sha256'])
sys.path[:0] = lock['sys_path_prefix']
from masy.water_diagnostics import WaterDiagnostics
from masy.gpu_contract import leaves
from masy.paired_terrain_runner import _Run, _plain
import numpy as np

fixture_manifest = json.loads((T/'probe_fixtures_manifest.json').read_text())
require(fixture_manifest['syrup_commit'] == lock['qualification']['sources']['syrup']['commit'], 'fixture source differs from frozen SYRUP')
for rel, sha in fixture_manifest['files'].items():
    require(hashlib.sha256((T/'probe_fixtures'/rel).read_bytes()).hexdigest() == sha, 'fixture source changed')
helper = T/'probe_fixtures/phase2_floating_pond/fpond_builders.py'
helper_sha = hashlib.sha256(helper.read_bytes()).hexdigest()
spec = importlib.util.spec_from_file_location('water_diagnostic_probe_helpers', helper)
builder = importlib.util.module_from_spec(spec)
spec.loader.exec_module(builder)
outcomes = []
for observed in (False, True):
    event, state, *_ = builder.make(end_s=1.0)
    if observed:
        log = WaterDiagnostics(T/'native_probe_messages_LOCAL_ONLY.jsonl')
        with log.observe_steps(event, event_id='illustrative_water', occurrence_kind='storm'):
            result = event.evolve(state, 1.0)
        log.evolve_result(result, event_id='illustrative_water', occurrence_kind='storm', call=1, start_s=0.0)
    else:
        result = event.evolve(state, 1.0)
    rows = leaves(result.state, 'state') + leaves(event.vertical.current_payload(result.state.hydraulic.soil_water_m), 'payload')
    digest = hashlib.sha256()
    for name, array in rows:
        digest.update(name.encode())
        digest.update(np.ascontiguousarray(array).tobytes())
    outcomes.append(dict(observed=observed, t_s_hex=float(result.state.t_s).hex(),
        n_accepted_steps=result.n_accepted_steps, n_rejected_attempts=result.n_rejected_attempts,
        stop_reason=result.stop_reason, arrays_sha256=digest.hexdigest(), audit=_plain(event.audit(result.state))))
    if observed:
        from types import SimpleNamespace
        # Exercise the actual failure inspector with genuine native state/payload.
        probe_dir = T/'native_failure_inspection_LOCAL_ONLY'
        probe_dir.mkdir()
        args = SimpleNamespace(detailed_water_diagnostics=False, failure_diagnostics=False)
        run = _Run(probe_dir, args, {}, None)
        run.active_event, run.water_debug = 'illustrative_water', log
        run.active_water_state, run.active_water_event = result.state, event
        run.policy = SimpleNamespace(admit=lambda *_args, **_kw: None)  # CPU-only quota fixture
        inspection = run.save_active_water_diagnostic()
        require(inspection['combined_restart'] is False, 'inspection must not claim restart')
        require((probe_dir/inspection['metadata']).is_file(), 'inspection metadata missing')
        with np.load(probe_dir/inspection['file'], allow_pickle=False) as arrays:
            require(len(arrays.files) == len(rows), 'inspection array count differs')
        log.close()
require(outcomes[0]['arrays_sha256'] == outcomes[1]['arrays_sha256'], 'observer altered native arrays')
require(outcomes[0]['audit'] == outcomes[1]['audit'], 'observer altered native audits')
require(hashlib.sha256(helper.read_bytes()).hexdigest() == helper_sha, 'probe helper changed')
from masy.triplet_runtime import check_import_sources
origins = check_import_sources(lock, sys.modules)
(T/'native_probe_LOCAL_ONLY.json').write_text(json.dumps(dict(
    source_lock_sha256=ref['sha256'], helper_sha256=helper_sha,
    runs=outcomes, bitwise_arrays_and_audits_equal=True, native_failure_inspector_passed=True,
    native_import_origins=origins, rejection_scope='Real native success-path equivalence; injected native-rejection and log-failure paths tested separately.'), indent=2)+'\n')
print('native CPU observer: bitwise state/audit equality; genuine active-state inspector passed', flush=True)
