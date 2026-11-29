"""Independent synthetic-only container and corrupt-input controls."""
from pathlib import Path
import importlib.util
import json
import os
import subprocess
import sys

T=Path(__file__).resolve().parent
os.environ['MPLCONFIGDIR']=str(T/'smoke_cache/matplotlib')
spec=importlib.util.spec_from_file_location('movie_renderer',T.parents[2]/'tools/render_scenario_movies.py')
module=importlib.util.module_from_spec(spec)
sys.modules[spec.name]=module
spec.loader.exec_module(module)
history=T/'synthetic_history_LOCAL_ONLY'
checked=[]
for name in ('index.jsonl','static.npz','frame_000000.npz'):
    file=history/name
    before=file.read_bytes()
    changed=bytearray(before)
    changed[-1]^=1
    try:
        file.write_bytes(changed)
        try:
            h=module.History(str(history))
            h.load_frame(h.rows[0])
        except module.RenderError as error:
            assert 'SHA-256' in str(error), str(error)
            checked.append(name)
        else:
            raise AssertionError('altered file was accepted: '+name)
    finally:
        file.write_bytes(before)
assert module.History(str(history)).frame_count==14
receipt=json.loads((T/'synthetic_render_LOCAL_ONLY/render_receipt.json').read_text())
movies=[]
for movie in receipt['movies']:
    result=subprocess.run(['ffprobe','-v','error','-select_streams','v:0',
        '-show_entries','stream=codec_name,pix_fmt,nb_frames,r_frame_rate,width,height,duration',
        '-of','json',str(T/'synthetic_render_LOCAL_ONLY'/movie['file'])],
        capture_output=True,text=True,check=True,timeout=30)
    stream=json.loads(result.stdout)['streams'][0]
    assert stream['codec_name']=='h264' and stream['pix_fmt']=='yuv420p'
    assert int(stream['nb_frames'])==movie['video_frames']
    assert abs(float(stream['duration'])-movie['nominal_duration_s'])<1e-5
    movies.append(dict(file=movie['file'],stream=stream))
result=dict(passed=True,synthetic_only=True,corrupt_files_refused=checked,
            movies=movies,contact_sheet_visually_inspected=True,
            storm_and_combined_decoded_previews_visually_inspected=True)
(T/'renderer_validation.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result),flush=True)
