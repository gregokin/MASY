"""Bind finished local media to the independently audited recorded history."""
if not __debug__:
    raise RuntimeError('audit assertions must be enabled; do not use optimized Python')
from pathlib import Path
import argparse
from fractions import Fraction
import hashlib
import json
import subprocess

ap=argparse.ArgumentParser();ap.add_argument('run');ap.add_argument('movies');a=ap.parse_args()
R=Path(a.run).resolve();D=Path(a.movies).resolve()
audit=json.loads((R/'independent_movie_audit.json').read_text())
receipt=json.loads((D/'render_receipt.json').read_text())
assert audit['passed']
assert receipt['history']['manifest_sha256']==audit['movie_manifest_sha256']
assert receipt['storm']['event_id']==audit['selected_event_id']
assert receipt['renderer']['script_sha256']==audit['renderer_script_sha256']
expected={'storm_water.mp4','storm_bed_change.mp4','storm_soil_water.mp4','combined_wind_water_growth.mp4'}
assert {m['file'] for m in receipt['movies']}==expected
assert len(receipt['movies'])==4
verified=[]
for movie in receipt['movies']:
    file=D/movie['file']
    assert hashlib.sha256(file.read_bytes()).hexdigest()==movie['sha256']
    assert file.stat().st_size==movie['bytes']
    frames=audit['frame_count'] if movie['file'].startswith('combined_') else audit['storm_recorded_frames']
    assert movie['recorded_frames']==frames
    if not movie['file'].startswith('combined_'):
        assert movie['video_frames']==frames
    done=subprocess.run(['ffprobe','-v','error','-select_streams','v:0','-count_frames',
        '-show_entries','stream=codec_name,pix_fmt,nb_frames,nb_read_frames,r_frame_rate,width,height,duration',
        '-of','json',str(file)],capture_output=True,text=True,check=True,timeout=120)
    stream=json.loads(done.stdout)['streams'][0]
    assert stream['codec_name']=='h264' and stream['pix_fmt']=='yuv420p'
    assert int(stream['nb_frames'])==int(stream['nb_read_frames'])==movie['video_frames']
    assert Fraction(stream['r_frame_rate'])==movie['fps']
    assert stream['width']==movie['width_px'] and stream['height']==movie['height_px']
    assert abs(float(stream['duration'])-movie['video_frames']/movie['fps'])<=1e-6
    verified.append(dict(file=movie['file'],stream=stream,sha256=movie['sha256'],bytes=movie['bytes']))
assert hashlib.sha256((D/'contact_sheet.png').read_bytes()).hexdigest()==receipt['contact_sheet']['sha256']
result=dict(passed=True,movie_manifest_sha256=audit['movie_manifest_sha256'],
    render_receipt_sha256=hashlib.sha256((D/'render_receipt.json').read_bytes()).hexdigest(),
    movies=verified,contact_sheet_sha256=receipt['contact_sheet']['sha256'])
(D/'independent_media_audit.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result),flush=True)
