"""Freeze the authorized paired experiment's small inputs; no physical run."""
from pathlib import Path
import hashlib
import json
import shutil

import yaml

T = Path(__file__).resolve().parent
P = T
F = T / 'initial_bed_01_LOCAL_ONLY'
G = F / 'genesis'


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def main():
    baseline = json.loads((T / 'baseline.json').read_text())
    case_source = json.loads((T / 'initial_inputs_LOCAL_ONLY/manifest.json').read_text())
    acceptance=json.loads((T/'preprocessing_acceptance.json').read_text())
    gm=acceptance['native_genesis_manifest']
    assert Path(gm['path'])==G/'manifest_v2.json' and sha(gm['path'])==gm['sha256']
    assert sha(T/'initial_inputs_LOCAL_ONLY/manifest.json')==acceptance['initial_case_manifest_sha256']
    exit_record=json.loads((F/'exit.json').read_text())
    assert exit_record['exit_code']==0 and exit_record['reaped'] and exit_record['termination_reason'] is None
    genesis = json.loads(Path(gm['path']).read_text())
    assert genesis['native_cuda_already_committed']
    assert set(genesis['artifacts'])=={'native_state.npz','committed_topography.npz','sediment_ledger.npz','initial_available_fraction.npy','elevation_south_first.npy'}
    for name, meta in genesis['artifacts'].items():
        assert (G / name).stat().st_size == meta['bytes'] and sha(G / name) == meta['sha256']
    for name in ('case.yaml','model.yaml','slope.yaml','wind.yaml','source/surface.asc','source/base.asc'):
        assert sha(F/'case'/name)==case_source['artifacts']['case/'+name]
    soil = T.parent/'paired_wind_water_runs_20261130/inputs_wind_02_LOCAL_ONLY'
    assert sha(soil/'input_manifest.json')==baseline['prior_wind_input_manifest_sha256']
    old_manifest=json.loads((soil/'input_manifest.json').read_text())
    preset=soil/'jorn_defaults.json';ref=soil/'jorn_soil_reference.json'
    assert sha(preset)==old_manifest['files']['jorn_defaults.json']
    assert sha(ref)==old_manifest['files']['jorn_soil_reference.json']
    pr=json.loads(preset.read_text())
    assert sha(ref)==pr['source']['case_file_sha256']
    selected = []
    for kind in ('wind', 'null'):
        root = T / ('inputs_' + kind + '_02_LOCAL_ONLY')
        root.mkdir()
        for rel in ('case.yaml', 'model.yaml', 'wind.yaml', 'slope.yaml',
                    'source/surface.asc', 'source/base.asc'):
            target = root / 'case' / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(F / 'case' / rel, target)
        model = yaml.safe_load((root / 'case/model.yaml').read_text())
        original_capacity = model['particle_transport']['max_active_cohorts']
        model['particle_transport']['max_active_cohorts'] = 1500000
        (root / 'case/model.yaml').write_text(yaml.safe_dump(model, sort_keys=False))
        for file in ('wind.yaml', 'null.yaml'):
            assert sha(T/'initial_inputs_LOCAL_ONLY'/file)==case_source['artifacts'][file]
            shutil.copyfile(T / 'initial_inputs_LOCAL_ONLY' / file, root / file)
        # Native case compilation must have a matching complete authored record.
        shutil.copyfile(root / (kind + '.yaml'), root / 'case/wind.yaml')
        assert sha(F/'case/processed/regional_slope.npz')==acceptance['native_case_regional_plane_sha256']
        shutil.copyfile(F / 'case/processed/regional_slope.npz', root / 'reference_regional_slope.npz')
        shutil.copyfile(preset, root / 'jorn_defaults.json')
        shutil.copyfile(ref, root / 'jorn_soil_reference.json')
        (root / 'scenario.csv').write_text(
            '# schema=masy.paired_bare_sequence.v1\n'
            '# water_duration_s=600\n# water_intensity_mm_h=360\n'
            '# event_chunk_s=1\n# max_event_calls=7200\n# max_recession_occurrences=16\n'
            '# water_movie_interval_s=10\n# recession_movie_interval_s=60\n'
            'event_id,event_type,event_file\n'
            f'wind_1,wind,{kind}.yaml\nwater_1,water,\n'
            f'wind_2,wind,{kind}.yaml\nwater_2,water,\n')
        files = {str(p.relative_to(root)): sha(p) for p in sorted(root.rglob('*')) if p.is_file()}
        manifest = dict(schema='masy.paired_bare_inputs.v1', files=files, scenario_kind=kind,
                        controls=dict(friction_factor=5.0),
                        genesis=dict(directory=str(G), manifest_sha256=gm['sha256']),
                        provenance=dict(nodata_value=-32767.,
                        reference_regional_plane_sha256=sha(root / 'reference_regional_slope.npz'),
                        engineering_cohort_capacity=dict(original=original_capacity, selected=1500000,
                            basis='Explicit single-GPU admission; native laws/bins/timesteps unchanged. Overflow refuses.'),
                        approved_boundary_rule='fixed local downhill continuation; close uphill faces at water boundaries; no reopening',
                        avalanche_relaxed_tif=baseline['approved_dem']['path'],
                        rotation_source_sha256=baseline['approved_dem']['sha256'],
                        source_grid_directions_deg=case_source['source_grid_directions_deg'],
                        local_directions_deg=case_source['local_directions_deg'],
                        initial_full_native_digest=genesis['full_native_roundtrip_digest']))
        mf = root / 'input_manifest.json'
        mf.write_text(json.dumps(manifest, indent=2) + '\n')
        assert sha(preset) == files['jorn_defaults.json'] and sha(ref) == files['jorn_soil_reference.json']
        selected.append(dict(kind=kind, directory=str(root), manifest_sha256=sha(mf),
                             common_native_genesis_sha256=gm['sha256']))
    assert sha(gm['path']) == gm['sha256']
    (T / 'pair_inputs_02.json').write_text(json.dumps(selected, indent=2) + '\n')
    print(json.dumps(selected))


if __name__ == '__main__':
    main()
