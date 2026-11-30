"""Actual CUDA qualification on immutable source and small synthetic terrain."""
from pathlib import Path
import hashlib
import json
import sys

T = Path(__file__).resolve().parent
R = Path(sys.argv[1]).resolve(strict=True)
S = T / 'footprint_cuda_source_01'
B = T.parent / 'current_triplet_irregular_20261123/maple_runtime_02/cache/a8131af38a8619505fa1007d67093f103b92621362c887ba71b7b9963afb52a6'
manifest = json.loads((T/'footprint_cuda_source_01_manifest.json').read_text())


def recheck():
    for name, sha in manifest.items():
        assert hashlib.sha256((S/name).read_bytes()).hexdigest() == sha


recheck()
sys.path[:0] = [str(S/'src'), str(B/'source/src'), str(B/'editable')]
import cupy as cp
import pytest
import maple
import maple_syrup
assert Path(maple.__file__).resolve().is_relative_to(B/'source/src')
assert Path(maple_syrup.__file__).resolve().is_relative_to(S/'src')
assert cp.cuda.runtime.getDevice() == 0
code = pytest.main(['-q', '-p', 'no:cacheprovider', str(S/'test_footprint_outlets.py'),
                    '-k', 'compiled_backends or actual_native'])
recheck()
record = dict(exit_code=int(code), immutable_source_manifest_sha256=hashlib.sha256(
    (T/'footprint_cuda_source_01_manifest.json').read_bytes()).hexdigest(),
    actual_module_origins=dict(maple=maple.__file__, syrup=maple_syrup.__file__),
    cupy=cp.__version__, cuda_runtime=cp.cuda.runtime.runtimeGetVersion(),
    cuda_driver=cp.cuda.runtime.driverGetVersion(), synthetic=True, full_scenario=False)
(R/'result.json').write_text(json.dumps(record,indent=2)+'\n')
print(json.dumps(record),flush=True)
raise SystemExit(code)
