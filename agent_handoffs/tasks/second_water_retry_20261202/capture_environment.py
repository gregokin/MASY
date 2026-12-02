"""Record the actual existing interpreter/packages/compiled libraries; install nothing."""
from pathlib import Path
import hashlib
import importlib.metadata as md
import json
import os
import sys

T = Path(__file__).resolve().parent
def require(condition, message):
    if not condition:
        raise ValueError(message)

require(sys.prefix == '/home/okin/MAPLE/.venv-cupy', 'unexpected interpreter environment')
root = Path(sys.prefix).resolve()
packages = {}
libraries = {}
for dist in md.distributions():
    name = dist.metadata.get('Name', '')
    packages[name] = dist.version
    normalized = name.lower().replace('_', '-')
    if normalized not in ('numpy', 'scipy', 'numba', 'llvmlite', 'cupy-cuda12x') and not normalized.startswith('nvidia-'):
        continue
    for entry in dist.files or ():
        if '.so' not in Path(entry).name:
            continue
        path = Path(dist.locate_file(entry)).resolve(strict=True)
        require(path.is_relative_to(root), 'library outside selected environment')
        if not path.is_file() or str(path) in libraries:
            continue
        require(path.stat().st_size < 1 << 30, 'library exceeds hashing budget')
        digest = hashlib.sha256()
        with path.open('rb') as stream:
            while data := stream.read(1 << 20):
                digest.update(data)
        libraries[str(path)] = dict(bytes=path.stat().st_size, sha256=digest.hexdigest())
exe = Path(sys.executable).resolve(strict=True)
record = dict(schema='masy.water_retry_environment.v1', python_executable=sys.executable,
    python_realpath=str(exe), python_version=sys.version, python_sha256=hashlib.sha256(exe.read_bytes()).hexdigest(),
    packages=packages, compiled_libraries=libraries, no_installations=True)
target = T/'environment_manifest_LOCAL_ONLY.json'
with target.open('x') as stream:
    stream.write(json.dumps(record, indent=2, sort_keys=True)+'\n')
print(json.dumps(dict(file=str(target), sha256=hashlib.sha256(target.read_bytes()).hexdigest(),
    python_sha256=record['python_sha256'], packages=len(packages), compiled_libraries=len(libraries))), flush=True)
