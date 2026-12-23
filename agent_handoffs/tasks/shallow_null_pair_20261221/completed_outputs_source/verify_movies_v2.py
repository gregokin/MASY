"""Fully decode CPU movies and authenticate all retained source/proof hashes."""
from pathlib import Path
import hashlib
import json
import os
import subprocess
import datetime

HERE=Path(__file__).resolve().parent


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1 << 20),b''):h.update(block)
    return h.hexdigest()


def main():
    assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    record=json.loads((HERE/'movies_01_LOCAL_ONLY/render_receipt_LOCAL_ONLY.json').read_text())
    assert record['complete'] is True and record['physical_model_actions']==0 and record['cpu_only'] is True
    assert record['physical_fields_interpolated'] is False and record['original_reference_preserved'] is True
    assert record['selected_source_frames']==220 and len(record['movies'])==6
    output=HERE/'playback_checks_LOCAL_ONLY';output.mkdir(exist_ok=False)
    decoded=[]
    for i,movie in enumerate(record['movies']):
        path=Path(movie['path']);assert path.parent==HERE/'movies_01_LOCAL_ONLY'
        assert sha(path)==movie['sha256']
        command=['ffmpeg','-v','error','-threads','1','-i',str(path),'-map','0:v:0','-threads','1','-f','null','-']
        result=subprocess.run(command,capture_output=True,text=True,timeout=60)
        (output/f'decode_{i:02d}_stderr_LOCAL_ONLY.log').write_text(result.stderr)
        assert result.returncode==0 and not result.stderr.strip(),(path,result.stderr)
        decoded.append(dict(path=str(path),sha256=movie['sha256'],frames=movie['frames'],
            complete_decode=True,exit_code=result.returncode,reaped=True,command=command))
    plan=json.loads((HERE/'render_plan02_LOCAL_ONLY.json').read_text())
    for item in plan['references']:assert sha(item['path'])==item['sha256'],item['path']
    history=json.loads(Path(plan['history']['path']).read_text())
    for row in history['rows']:assert sha(Path(row['source_root'])/row['file'])==row['sha256']
    selected=next(m for m in record['movies'] if Path(m['path']).name.endswith('_triptych.mp4'))
    peak=next(p['source_index'] for p in record['previews'] if Path(p['path']).name=='peak_water.png')
    previews=[]
    for name,index in [('initial',0),('peak_water',peak),('final',selected['frames']-1)]:
        path=output/(name+'.png')
        command=['ffmpeg','-v','error','-threads','1','-i',selected['path'],
            '-vf',f'select=eq(n\\,{index})','-frames:v','1','-threads','1',str(path)]
        r=subprocess.run(command,capture_output=True,text=True,timeout=30)
        assert r.returncode==0 and path.is_file(),r.stderr
        previews.append(dict(path=str(path),sha256=sha(path),decoded_frame_index=index))
    result=dict(verified=True,utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        movies_fully_decoded=decoded,decoded_video_previews=previews,source_and_proof_hashes_unchanged=True,
        physical_model_actions=0,cpu_only=True,visual_inspection_still_required=True)
    with (HERE/'movies_verified_LOCAL_ONLY.json').open('x') as f:json.dump(result,f,indent=2);f.write('\n')
    print('All six movies fully decoded; source and proof hashes unchanged; actual video previews ready')


if __name__=='__main__':main()
