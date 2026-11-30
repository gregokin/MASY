"""Freeze the authorized paired experiment's small inputs; no physical run."""
from pathlib import Path
import hashlib
import json
import shutil

import yaml

T = Path(__file__).resolve().parent
P = T.parent / 'paired_wind_water_relaxed_20261130'
F = P / 'gpu_relaxation_full_01_LOCAL_ONLY'
G = F / 'genesis'


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def main():
    acceptance = json.loads((P / 'preprocessing_acceptance.json').read_text())
    gm = acceptance['native_genesis_manifest']
    assert Path(gm['path']) == G / 'manifest_v2.json'
    assert sha(gm['path']) == gm['sha256']
    genesis = json.loads(Path(gm['path']).read_text())
    assert genesis['native_cuda_already_committed']
    for name, meta in genesis['artifacts'].items():
        assert (G / name).stat().st_size == meta['bytes'] and sha(G / name) == meta['sha256']
    for name, meta in acceptance['case_context'].items():
        assert sha(F / 'case' / name) == meta['sha256']
    soil = Path('/home/okin/SYRUP')
    preset = soil / 'cases/subsurface_validation/jorn_defaults.json'
    pr = json.loads(preset.read_text())
    ref = soil / pr['source']['case_file']
    assert sha(ref) == pr['source']['case_file_sha256']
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
            shutil.copyfile(P / 'inputs_LOCAL_ONLY' / file, root / file)
        # Native case compilation must have a matching complete authored record.
        shutil.copyfile(root / (kind + '.yaml'), root / 'case/wind.yaml')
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
                        avalanche_relaxed_tif=acceptance['geotiff']['path'],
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
