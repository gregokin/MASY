"""Use the upstream qualified wet-day numerical budget; preserve all physics."""
from pathlib import Path
import hashlib
import json
import shutil
import sys

T = Path(__file__).resolve().parent
OLD = T.parent / 'moab_240s_rain_20261128/hybrid_case_240s_LOCAL_ONLY'
NEW = T / 'hybrid_case_wet_budget_LOCAL_ONLY'
sys.path.insert(0, '/home/okin/MASY/src')
from masy.terrain_runner import validate_inputs
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
expected = '8502299708f291f643ae62c67371979bc17e89ed7176304c0328a199409bd38b'
_, prior, _ = validate_inputs(OLD, expected)
NEW.mkdir()
for rel, digest in prior['files'].items():
    dst = NEW / rel
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(OLD / rel, dst)
    assert sha(dst) == digest, rel
controls = NEW / 'coupling_controls.json'
data = json.loads(controls.read_text())
before = dict(data['day_time'])
assert before == dict(max_dt_s=3600.0, min_dt_s=0.0009765625, max_retries=12, max_steps=50000)
data['day_time']['max_retries'] = 30
data['day_time']['max_steps'] = 2_000_000
controls.write_text(json.dumps(data, indent=2)+'\n')
record = json.loads((OLD / 'input_manifest.json').read_text())
record['files']['coupling_controls.json'] = sha(controls)
record['input_builder_sha256'] = sha(Path(__file__))
record['numerical_guard_correction'] = dict(parent_input_manifest_sha256=expected,
    original_day_control=before, corrected_day_control=data['day_time'],
    source='SYRUP tests/phase2_floating_event_daily_bridge/test_wet_day.py CTL',
    changed_input_files=['coupling_controls.json'], physics_and_forcing_unchanged=True)
(NEW / 'input_manifest.json').write_text(json.dumps(record, indent=2)+'\n')
validate_inputs(NEW, sha(NEW / 'input_manifest.json'))
changed = [rel for rel, digest in prior['files'].items() if sha(NEW / rel) != digest]
assert changed == ['coupling_controls.json'], changed
assert (NEW / 'plan/weather.csv').read_bytes() == (OLD / 'plan/weather.csv').read_bytes()
receipt = dict(input_directory=str(NEW), input_manifest_sha256=sha(NEW / 'input_manifest.json'),
    parent_input_manifest_sha256=expected, changed_input_files=changed, before=before,
    after=data['day_time'], model_physics_and_weather_unchanged=True,
    source_file_sha256=sha(T.parent / 'current_triplet_irregular_20261123/syrup_candidate/tests/phase2_floating_event_daily_bridge/test_wet_day.py'))
(T / 'input_preparation_receipt.json').write_text(json.dumps(receipt, indent=2)+'\n')
print(json.dumps(receipt), flush=True)
