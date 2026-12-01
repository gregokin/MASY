"""Activate the new sealed, source-verified runtime for native preprocessing."""
from pathlib import Path
import hashlib
import json
import stat
import sys


def activate():
    task = Path(__file__).resolve().parent
    prepared = json.loads((task / 'runtime_01/prepared.json').read_text())
    ref = prepared['lock']
    expected = json.loads((task / 'baseline.json').read_text())['runtime_lock']
    if ref != expected:
        raise ValueError('runtime differs from independently pinned task baseline')
    raw = Path(ref['path']).read_bytes()
    if hashlib.sha256(raw).hexdigest() != ref['sha256']:
        raise ValueError('preprocessing lock changed')
    lock = json.loads(raw)
    source = Path(lock['objects']['masy']['path']) / 'source'
    for row in lock['qualification']['sources']['masy']['files']:
        relative, size, sha = row[:3]
        p = source / relative
        st = p.lstat()
        if not stat.S_ISREG(st.st_mode) or st.st_mode & 0o222 or st.st_size != size:
            raise ValueError('mutable or incompatible frozen MASY source')
        if hashlib.sha256(p.read_bytes()).hexdigest() != sha:
            raise ValueError('frozen MASY source changed')
    sys.path.insert(0, str(source / 'src'))
    from masy import triplet_terrain_runtime as runtime
    runtime.verify(ref['path'], expected_sha256=ref['sha256'])
    sys.path[:0] = lock['sys_path_prefix']
    return lock, Path(lock['qualification']['maple_bundle']['target'])
