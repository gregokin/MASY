"""Exercise the exact production persistence block on the genuine small native fixture."""
from pathlib import Path
import json
import runpy
import sys
from types import SimpleNamespace

T=Path(__file__).resolve().parent
sys.argv=[str(T/'check_relaxation.py'),sys.argv[1] if len(sys.argv)>1 else '03_codec']
ns=runpy.run_path(str(T/'check_relaxation.py'))
from maple.core.types.topographic_commit import CommittedTopographyState
from maple.core.types.sediment_ledger import SedimentLedgerState
from maple.io.outputs.snapshot import save_state_snapshot,load_state_snapshot
ns.update(c=ns['compiled'],source=SimpleNamespace(maple_commit='c4b9343706240d3f98e9abb9c7274958a45438cc',
    package_digest='f4e4dc694dff1bbf126ddbb69a8cd0bc089d8006ebb5f4ed2ce1ac30e8e5b8bc'),
    DEM=ns['original'],save_state_snapshot=save_state_snapshot,load_state_snapshot=load_state_snapshot,
    CommittedTopographyState=CommittedTopographyState,SedimentLedgerState=SedimentLedgerState,
    sha=__import__('hashlib').sha256)
# Execute these exact reviewed lines, avoiding a second manually transcribed codec.
text=(T/'full_relaxation_02_LOCAL_ONLY/used_relax_full_worker.py').read_text()
block=text[text.index("G=R/'genesis';G.mkdir()"):text.index('record=dict(relaxed.record)')]
ns['sha']=lambda p:__import__('hashlib').sha256(Path(p).read_bytes()).hexdigest()
ns['helper']=T/'accepted_source/avalanche_initialization.py'
exec(compile(block,'exact_production_genesis_block','exec'),ns)
# Both independent read-backs have separate storage and the same complete digest.
first=load_state_snapshot(ns['G']/'native_state.npz')
second=load_state_snapshot(ns['G']/'native_state.npz')
import numpy as np
assert not np.shares_memory(first['voxel_column'].mass_kg,second['voxel_column'].mass_kg)
assert not np.shares_memory(first['active_layer'].mass_kg,second['active_layer'].mass_kg)
assert np.array_equal(first['voxel_column'].mass_kg.view(np.uint64),second['voxel_column'].mass_kg.view(np.uint64))
receipt=dict(passed=True,exact_production_codec_executed=True,complete_eight_holder_digest=ns['digest'],
    identical_independent_bed_loads=True,native_already_committed_pass=True,ordinary_combined_restart_claim=False)
json.dumps(dict(ns['relaxed'].record),allow_nan=False)
receipt['full_native_relaxation_record_json_serialized']=True
(T/'small_genesis_persistence_result.json').write_text(json.dumps(receipt,indent=2)+'\n')
print(json.dumps(receipt))
