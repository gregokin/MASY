"""Freeze native Python source and synthetic tests for bounded GPU qualification.

This explicit development capsule is not an accepted source lock or production
runtime. It never copies scenario data or saved model payloads.
"""
from pathlib import Path
import argparse
import hashlib
import json
import os
import stat

TASK = Path(__file__).resolve().parent


def census(root):
    result = {}
    for directory in ('src', 'tests'):
        for path in sorted((root/directory).rglob('*.py')):
            if path.is_symlink() or not path.is_file():
                raise RuntimeError('regular source files only')
            raw = path.read_bytes()
            result[str(path.relative_to(root))] = dict(sha256=hashlib.sha256(raw).hexdigest(), bytes=len(raw))
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--attempt', type=int, choices=range(1, 5), default=1)
    args = ap.parse_args()
    source = TASK/'syrup_worktree'
    before = census(source)
    if not any(n.startswith('tests/wind_erosion_water_loss/') for n in before):
        raise RuntimeError('new native policy tests are not ready')
    root = TASK/f'component_capsule_{args.attempt:02d}_LOCAL_ONLY'
    root.mkdir(exist_ok=False)
    for name, row in before.items():
        raw = (source/name).read_bytes()
        if hashlib.sha256(raw).hexdigest() != row['sha256']:
            raise RuntimeError('source changed during capsule creation: '+name)
        out = root/'source'/name
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(raw)
        out.chmod(0o444)
    if census(source) != before:
        raise RuntimeError('source/test roster or bytes changed during capsule creation')
    doc = dict(development_snapshot=True, accepted_source_lock=False,
        source_repo=str(source), baseline='8e6fc88a5d9bb988d4dd010001cabea590c2cc70',
        saved_payloads_copied=False, files=before)
    raw = (json.dumps(doc, sort_keys=True, indent=2)+'\n').encode()
    manifest = root/'manifest.json'
    manifest.write_bytes(raw)
    manifest.chmod(0o444)
    for parent, dirs, files in os.walk(root, topdown=False):
        Path(parent).chmod(0o555)
    old = json.loads((TASK.parent/'thin_soil_numerics_20261208/runtime_01_LOCAL_ONLY/prepared.json').read_text())['lock']
    if hashlib.sha256(Path(old['path']).read_bytes()).hexdigest() != old['sha256']:
        raise RuntimeError('baseline MAPLE runtime lock changed')
    ref = dict(capsule=str(root), capsule_sha256=hashlib.sha256(raw).hexdigest(),
        lock=old['path'], lock_sha256=old['sha256'],
        description='frozen new native source/tests over unchanged explicitly selected MAPLE integration runtime')
    with (TASK/f'component_cuda_refs_{args.attempt:02d}_LOCAL_ONLY.json').open('x') as stream:
        json.dump(ref,stream,indent=2)
    print(json.dumps(dict(source_files=len(before), **ref)))


if __name__ == '__main__':
    main()
