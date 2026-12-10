"""Clone approved shallow inputs, changing only explicit wind water policy/schema.

All terrain, forcing, genesis and old inputs stay local and unchanged.
"""
from pathlib import Path
import argparse
import hashlib
import json
import shutil
import sys

TASK = Path(__file__).resolve().parent
OLD = TASK.parent/'shallow_basal_drainage_20261207'


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for b in iter(lambda: stream.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument('kind', choices=('short', 'full'))
    a = p.parse_args(argv)
    sys.dont_write_bytecode = True
    sys.path[:0] = [str(TASK/'masy_worktree/src'), str(TASK/'syrup_worktree/src'),
        str(TASK.parent/'upstream_integration_20261203/maple_worktree/src')]
    from masy import paired_shallow_wind_loss_wtw_runner as runner
    source = OLD/(a.kind+'_inputs_01_LOCAL_ONLY')
    original_path = source/'input_manifest.json'
    original_sha = sha(original_path)
    prior_ref = json.loads((OLD/(a.kind+'_input_ref_LOCAL_ONLY.json')).read_bytes())
    if Path(prior_ref['path']) != source or prior_ref['sha256'] != original_sha:
        raise RuntimeError('prior approved input manifest differs from its retained reference')
    old = json.loads(original_path.read_bytes())
    dest = TASK/(a.kind+'_inputs_01_LOCAL_ONLY')
    dest.mkdir(exist_ok=False)
    for name, digest in old['files'].items():
        before = sha(source/name)
        if before != digest:
            raise RuntimeError('original input changed: '+name)
        target = dest/name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source/name, target)
        if sha(target) != digest or sha(source/name) != digest:
            raise RuntimeError('input changed during the byte-exact clone: '+name)
    doc = dict(old)
    doc['schema'] = runner.INPUT_SCHEMA
    doc['controls'] = {**old['controls'], 'wind_soil_water_policy':'remove_net_erosion'}
    doc['provenance'] = {**old['provenance'], 'original_shallow_manifest_sha256':original_sha,
        'wind_water_policy_approved':'net eroded top thickness at each wind boundary, prewind layer water',
        'removed_water':'named external wind_erosion_loss_m3 under SYRUP authority',
        'deposition_water':'none added; retained inventories follow the existing floating layer frame',
        'water_cargo':'deferred by user; no sediment-water advection is implemented',
        'old_source_locks_unchanged':True}
    manifest = dest/'input_manifest.json'
    manifest.write_text(json.dumps(doc, indent=2)+'\n')
    runner.validate_inputs(dest, sha(manifest))
    if sha(original_path) != original_sha:
        raise RuntimeError('original manifest changed during cloning')
    ref = dict(path=str(dest), sha256=sha(manifest), kind=a.kind,
        model_launched=False, scientific_choices_pending=False)
    (TASK/(a.kind+'_input_ref_LOCAL_ONLY.json')).write_text(json.dumps(ref,indent=2)+'\n')
    print(json.dumps(ref))


if __name__ == '__main__':
    main()
