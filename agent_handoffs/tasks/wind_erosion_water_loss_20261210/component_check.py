"""Frozen-source native CUDA policy checks; no actual scenario datasets."""
from pathlib import Path
import argparse
import hashlib
import json
import os
import sys

UUID = 'GPU-5c8bd3d4-2885-82c6-a0f0-ad2b7f87b871'


def main(argv=None):
    p = argparse.ArgumentParser()
    for key in ('capsule', 'capsule-sha256', 'lock', 'lock-sha256', 'output'):
        p.add_argument('--'+key, required=True)
    p.add_argument('--suite', choices=('loss','native'), default='loss')
    a = p.parse_args(argv)
    root = Path(a.capsule)
    body = (root/'manifest.json').read_bytes()
    if hashlib.sha256(body).hexdigest() != a.capsule_sha256:
        raise RuntimeError('component source manifest changed')
    for name, row in json.loads(body)['files'].items():
        path = root/'source'/name
        if (path.is_symlink() or not path.is_file() or path.stat().st_mode & 0o222
                or hashlib.sha256(path.read_bytes()).hexdigest() != row['sha256']):
            raise RuntimeError('component source changed: '+name)
    body = Path(a.lock).read_bytes()
    if hashlib.sha256(body).hexdigest() != a.lock_sha256 or os.environ.get('CUDA_VISIBLE_DEVICES') != UUID:
        raise RuntimeError('pinned baseline MAPLE runtime and authorized GPU0 required')
    lock = json.loads(body)
    sys.dont_write_bytecode = True
    sys.path[:0] = [str(root/'source/src'), *lock['sys_path_prefix']]
    import cupy as cp
    import pytest
    from maple_syrup import floating_wind_water_loss as loss
    if (not Path(loss.__file__).resolve().is_relative_to(root/'source/src')
            or cp.cuda.runtime.getDeviceCount() != 1 or cp.cuda.Device().id != 0):
        raise RuntimeError('actual component origins/device differ')
    cp.get_default_memory_pool().set_limit(size=1 << 30)
    reports = []
    class Reports:
        def pytest_runtest_logreport(self, report):
            if report.when == 'call' or report.skipped:
                reports.append(dict(nodeid=report.nodeid, outcome=report.outcome,
                    reason=str(report.longrepr) if report.skipped else None))
    test_file = 'test_loss.py' if a.suite == 'loss' else 'test_native_handoff.py'
    code = pytest.main(['-q','-p','no:cacheprovider','-m','cuda',
        str(root/'source/tests/wind_erosion_water_loss'/test_file)], plugins=[Reports()])
    cp.cuda.Stream.null.synchronize()
    ok = code == 0 and any(r['outcome']=='passed' for r in reports) and not any(r['outcome']=='skipped' for r in reports)
    result = dict(complete=ok, scope='new native policy component; genuine full scenario tested separately',
        physical_uuid=UUID, suite=a.suite, capsule_sha256=a.capsule_sha256, baseline_runtime_lock_sha256=a.lock_sha256,
        source_origin=loss.__file__, reports=reports, pytest_exit_code=code,
        kernel=loss.kernel_record(), current_pool_bytes=cp.get_default_memory_pool().used_bytes())
    Path(a.output).write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(dict(complete=ok, passed=sum(r['outcome']=='passed' for r in reports),
        skipped=sum(r['outcome']=='skipped' for r in reports))))
    return 0 if ok else 1


if __name__ == '__main__':
    raise SystemExit(main())
