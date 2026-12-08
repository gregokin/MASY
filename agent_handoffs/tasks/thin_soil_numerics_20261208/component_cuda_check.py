"""Immutable-source synthetic CUDA admission/reconciliation qualification."""
from pathlib import Path
import argparse
import hashlib
import json
import os
import sys

def main():
    p = argparse.ArgumentParser()
    for key in ('capsule', 'capsule-sha256', 'lock', 'lock-sha256', 'output'):
        p.add_argument('--' + key, required=True)
    a = p.parse_args()
    root = Path(a.capsule)
    raw = (root / 'manifest.json').read_bytes()
    assert hashlib.sha256(raw).hexdigest() == a.capsule_sha256
    for name, row in json.loads(raw)['files'].items():
        f = root / 'source' / name
        assert f.is_file() and not f.is_symlink() and not f.stat().st_mode & 0o222
        assert hashlib.sha256(f.read_bytes()).hexdigest() == row['sha256']
    raw = Path(a.lock).read_bytes()
    assert hashlib.sha256(raw).hexdigest() == a.lock_sha256
    lock = json.loads(raw)
    uuid = 'GPU-5c8bd3d4-2885-82c6-a0f0-ad2b7f87b871'
    assert os.environ['CUDA_VISIBLE_DEVICES'] == uuid
    sys.path[:0] = [str(root / 'source/src'), *lock['sys_path_prefix']]
    import cupy as cp
    import pytest
    from maple_syrup import floating_soil_layers as fl
    from maple_syrup import subsurface_cuda_floating as cf
    assert Path(fl.__file__).resolve().is_relative_to(root / 'source/src')
    assert cp.cuda.runtime.getDeviceCount() == 1 and cp.cuda.Device().id == 0
    cp.get_default_memory_pool().set_limit(size=512 << 20)
    reports = []
    class Reports:
        def pytest_runtest_logreport(self, report):
            if report.when == 'call' or report.skipped:
                reports.append(dict(nodeid=report.nodeid, outcome=report.outcome,
                    skip_reason=str(report.longrepr) if report.skipped else None))
    code = pytest.main(['-q', '-p', 'no:cacheprovider', str(root / 'source/test_thin_capacity.py'), '-k', 'cuda'], plugins=[Reports()])
    assert code == 0
    assert sum(row['outcome'] == 'passed' for row in reports) >= 40
    assert not any('unavailable' in (row['skip_reason'] or '').lower() for row in reports)
    cp.cuda.Stream.null.synchronize()
    result = dict(complete=True, scope='synthetic component, not original seven-cell reproduction or coupled production',
        physical_uuid=uuid, syrup_origin=fl.__file__, capsule_sha256=a.capsule_sha256,
        original_runtime_lock_sha256=a.lock_sha256, kernel=cf.resident_provenance(), reports=reports,
        current_pool_bytes=cp.get_default_memory_pool().used_bytes())
    Path(a.output).write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps({'complete':True,'passed':sum(r['outcome']=='passed' for r in reports),
                      'skipped':sum(r['outcome']=='skipped' for r in reports)}))

if __name__ == '__main__':
    main()
