"""Make the user-requested 240-second variant without altering the prior case."""
from pathlib import Path
import hashlib
import json
import shutil
import sys

T = Path(__file__).resolve().parent
OLD = T.parent / 'current_triplet_irregular_20261123/hybrid_case_10_LOCAL_ONLY'
NEW = T / 'hybrid_case_240s_LOCAL_ONLY'
sys.path.insert(0, '/home/okin/MASY/src')
from masy.terrain_runner import validate_inputs

sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
baseline = json.loads((T / 'baseline.json').read_text())
prior_sha = baseline['prior_input_manifest_sha256']
_, original, _ = validate_inputs(OLD, prior_sha)
NEW.mkdir()
for rel, expected in original['files'].items():
    src, dst = OLD / rel, NEW / rel
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src, dst)
    assert sha(dst) == expected, rel
weather = NEW / 'plan/weather.csv'
text = weather.read_text()
before = '2030-06-03,25,2.592,6,360'
after = '2030-06-03,25,2.592,24,360'
assert text.count(before) == 1
weather.write_text(text.replace(before, after))
record = json.loads((OLD / 'input_manifest.json').read_text())
record['files']['plan/weather.csv'] = sha(weather)
record['input_builder_sha256'] = sha(Path(__file__))
record['forcing'] = ('Synthetic 8 days, two half-second winds, 5 mm reduced equality '
                     'and 24 mm full storm at 360 mm/hour for 240 seconds; native recession')
record['variation'] = dict(parent_input_manifest_sha256=prior_sha,
                          user_rain_seconds=240, intensity_mm_h=360, depth_mm=24,
                          changed_input_files=['plan/weather.csv'])
(NEW / 'input_manifest.json').write_text(json.dumps(record, indent=2) + '\n')
validate_inputs(NEW, sha(NEW / 'input_manifest.json'))
changed = [rel for rel, expected in original['files'].items() if sha(NEW / rel) != expected]
assert changed == ['plan/weather.csv'], changed
assert 3600 * 24 / 360 == 240
assert sha(OLD / 'input_manifest.json') == prior_sha
receipt = dict(input_directory=str(NEW), input_manifest_sha256=sha(NEW / 'input_manifest.json'),
               parent_input_manifest_sha256=prior_sha, changed_input_files=changed,
               all_other_input_files_byte_identical=True, rain_seconds=240, depth_mm=24,
               intensity_mm_h=360, total_scenario_rain_mm=29)
(T / 'input_preparation_receipt.json').write_text(json.dumps(receipt, indent=2) + '\n')
print(json.dumps(receipt), flush=True)
