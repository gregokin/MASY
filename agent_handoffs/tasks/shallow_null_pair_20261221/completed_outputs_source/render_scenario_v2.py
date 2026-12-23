"""CPU-only rendering of the authenticated single-run null-water-null-water history.

Original arrays stay local and read-only. No model entrypoint, interpolation,
physical restart or diagnostic-history mutation occurs. One frame is decoded
at a time. Constant-time playback holds the last recorded state.
"""
from pathlib import Path
from fractions import Fraction
import argparse
import hashlib
import importlib.util
import json
import math
import os
import subprocess
import sys
import zipfile

import numpy as np

HERE=Path(__file__).resolve().parent


def need(ok,why):
    if not ok:raise ValueError(why)


def sha(path):
    p=Path(path);need(p.is_file() and not p.is_symlink(),'regular source/output file required')
    h=hashlib.sha256()
    with p.open('rb') as f:
        for block in iter(lambda:f.read(1<<20),b''):h.update(block)
    return h.hexdigest()


def document(path):
    p=Path(path);need(not p.is_symlink() and p.stat().st_size<=8<<20,'bounded JSON required')
    return json.loads(p.read_text(),parse_constant=lambda s:(_ for _ in ()).throw(ValueError(s)))


def load_frame(reader,row,mask):
    path=Path(row['source_root'])/row['file']
    need(Path(row['file']).name==row['file'] and path.stat().st_size==row['bytes']<=4<<20,'bounded recorded frame required')
    need(sha(path)==row['sha256'],'recorded frame changed')
    with zipfile.ZipFile(path) as z:
        members=z.infolist()
        need(sorted(m.filename for m in members)==['elevation_m.npy','water_depth_m.npy']
            and all(m.file_size<=mask.size*8+4096 for m in members),'unexpected or unbounded native diagnostic array')
    return reader.frame(Path(row['source_root']),row,mask,np)


def main():
    ap=argparse.ArgumentParser(allow_abbrev=False);ap.add_argument('--plan',required=True);ap.add_argument('--plan-sha256',required=True)
    args=ap.parse_args();need(sha(args.plan)==args.plan_sha256,'render plan differs')
    plan=document(args.plan)
    need(plan['schema']=='masy.completed_four_event_cpu_render.v1' and plan['physical_model_actions']==0,'wrong render scope')
    for item in plan['references']:need(sha(item['path'])==item['sha256'],'render source/proof changed: '+item['path'])
    need(os.environ.get('CUDA_VISIBLE_DEVICES')=='' and all(os.environ.get(n)=='1' for n in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS']),
         'CPU-only single-thread environment required')
    proof=document(plan['completion_proof']['path'])
    need(sha(plan['completion_proof']['path'])==plan['completion_proof']['sha256'] and proof['completion_verified'] is True
         and proof['genuine_original_parent_wait'] is True and proof['physical_event_ids']==['wind_1','water_1','wind_2','water_2'],
         'independently authenticated physical four-event completion required')
    splice=document(plan['history']['path']);need(sha(plan['history']['path'])==plan['history']['sha256']
        and splice['complete'] is True and splice['metadata_only_histories_included'] is False,'history splice differs')
    rows=splice['rows'];need(len(rows)==proof['spliced_frames'] and 0<len(rows)<=2048,'bounded exact source-frame census required')
    roots={s['root'] for s in splice['history_sources']}
    need(len(roots)==1 and all(r['source_root'] in roots for r in rows),'history contains an extra source segment')
    for source in splice['history_sources']:
        for key in ['manifest','index','static']:need(sha(source[key]['path'])==source[key]['sha256'],'input history metadata changed')
    with np.load(Path(splice['initial_reference_root'])/'static.npz',allow_pickle=False) as f:
        mask,initial=f['active_mask'],f['initial_elevation_m']
    need(mask.dtype==np.bool_ and initial.dtype==np.float64 and initial.shape==mask.shape and mask.any()
         and mask.size<=131072 and list(mask.shape)==splice['shape'],'native footprint/reference differs')
    reference=plan['accepted_render_reference']
    need(reference in plan['references'],'accepted reader helper is not pinned')
    spec=importlib.util.spec_from_file_location('_accepted_cpu_render_helpers',reference['path'])
    reader=importlib.util.module_from_spec(spec);spec.loader.exec_module(reader)
    lo,hi,delta,watermax=math.inf,-math.inf,1e-6,1e-6
    peakindex,peakvolume=0,-1.
    for i,row in enumerate(rows):
        z,h=load_frame(reader,row,mask)
        if i==0:need(z.tobytes()==initial.tobytes(),'true original initial elevation differs')
        lo,hi=min(lo,float(z[mask].min())),max(hi,float(z[mask].max()))
        delta=max(delta,float(np.abs((z-initial)[mask]).max())*1000)
        watermax=max(watermax,float(h[mask].max())*1000)
        volume=float(h[mask].sum())*splice['dx_m']**2
        if volume>peakvolume:peakindex,peakvolume=i,volume
    hi=max(hi,lo+1e-6)
    mapping,step=reader.uniform_mapping(rows,splice['events'])
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.animation import FFMpegWriter
    from matplotlib.colors import SymLogNorm
    from matplotlib.ticker import ScalarFormatter
    need(FFMpegWriter.isAvailable(),'ffmpeg unavailable')
    output=Path(plan['output']);need(not output.exists() and output.parent.resolve()==HERE,'fresh local movie output required')
    output.mkdir()
    fields=dict(elevation=dict(title='Total elevation (m)',cmap='terrain',vmin=lo,vmax=hi),
        delta=dict(title='Elevation change (mm)\nfrom original initial surface',cmap='RdBu_r',vmin=-delta,vmax=delta),
        water=dict(title='Surface water depth (mm)',cmap='Blues',norm=SymLogNorm(linthresh=.01,vmin=0.,vmax=watermax)))
    jobs=[(('elevation',),'total_elevation',False),(('delta',),'delta_elevation',False),
        (('water',),'water_depth',False),(('elevation','delta','water'),'triptych',False),
        (('elevation','delta','water'),'triptych_15s_all_saved_states',False),
        (('elevation','delta','water'),'triptych_15s_constant_model_time',True)]
    movies=[];previews=[]
    for names,label,uniform in jobs:
        fig,axes=plt.subplots(1,len(names),figsize=(13.2,7.2) if len(names)>1 else (7.2,8.2),squeeze=False,layout='constrained')
        artists=[];extent=[0,mask.shape[1]*splice['dx_m'],0,mask.shape[0]*splice['dx_m']]
        for ax,name in zip(axes[0],names):
            kw=dict(fields[name]);title=kw.pop('title');ax.set_facecolor('#e9e9e9')
            artist=ax.imshow(np.ma.array(np.zeros(mask.shape),mask=~mask),origin='lower',extent=extent,interpolation='nearest',**kw)
            artists.append((name,artist));ax.set(title=title,xlabel='Model X (m)',ylabel='Model Y (m)')
            cb=fig.colorbar(artist,ax=ax,shrink=.8)
            if name!='water':cb.formatter=ScalarFormatter(useOffset=False);cb.update_ticks()
        title=fig.suptitle('5 cm zero-wind control | two 180 mm storms\nModel clock 99.99999 h | saved surface 999999.999 s',fontsize=12)
        note='Constant model-time rate; latest saved state held, some snapshots repeated/omitted.' if uniform else 'All selected recorded snapshots; equal playback per state, variable model-time increments.'
        fig.supxlabel(note+'\nNo interpolation. Delta from true time-zero surface; water symlog, linear below 0.01 mm.',fontsize=8)
        fig.canvas.draw();fig.set_layout_engine('none')
        sequence=mapping if uniform else [dict(source_index=i,model_clock_s_exact=str(Fraction(float.fromhex(row['physical_time_s_hex']))),
            event_id=row['event_id'],final=i==len(rows)-1) for i,row in enumerate(rows)]
        fps=Fraction(30) if uniform else Fraction(len(rows),15) if '15s' in label else Fraction(12)
        path=output/('thin_5cm_null_water_null_water_'+label+'.mp4');partial=path.with_suffix('.partial.mp4')
        writer=FFMpegWriter(fps=fps,codec='libx264',bitrate=3000,
            extra_args=['-pix_fmt','yuv420p','-threads','1','-movflags','+faststart'])
        cached=None
        with writer.saving(fig,str(partial),dpi=100):
            for item in sequence:
                i=item['source_index'];row=rows[i]
                if cached!=i:
                    z,h=load_frame(reader,row,mask);values=dict(elevation=z,delta=(z-initial)*1000,water=h*1000)
                    for name,artist in artists:artist.set_data(np.ma.array(values[name],mask=~mask))
                    cached=i
                clock=float(Fraction(item['model_clock_s_exact']));phase='final' if item['final'] else row['phase']
                event=item['event_id'] or ('final' if item['final'] else 'initial')
                saved_event=row['event_id'] or ('final' if row['phase']=='final' else 'initial')
                aliases={'wind_1':'null_1','wind_2':'null_2'}
                event=aliases.get(event,event);saved_event=aliases.get(saved_event,saved_event)
                display_phase=row['phase'].replace('wind_','null_',1) if row['phase'].startswith('wind_') else row['phase']
                title.set_text(f'5 cm zero-wind control | model event {event} | saved {saved_event}/{display_phase}\n'
                    f'Model clock {clock/3600:.5f} h ({clock:.3f} s) | saved surface {row["physical_time_s"]:.3f} s')
                writer.grab_frame()
                if label=='triptych' and i in (0,peakindex,len(rows)-1):
                    tag='initial' if i==0 else 'final' if i==len(rows)-1 else 'peak_water'
                    preview=output/(tag+'.png');fig.savefig(preview,dpi=100)
                    previews.append(dict(path=str(preview),sha256=sha(preview),source_index=i,physical_time_s=row['physical_time_s']))
        plt.close(fig)
        os.link(partial,path);partial.unlink()
        probe=subprocess.run(['ffprobe','-v','error','-select_streams','v:0','-show_entries',
            'stream=codec_name,width,height,nb_frames,avg_frame_rate,duration:format=duration','-of','json',str(path)],
            capture_output=True,text=True,timeout=30,check=True)
        meta=json.loads(probe.stdout);stream=meta['streams'][0]
        need(int(stream['nb_frames'])==len(sequence) and stream['codec_name']=='h264','encoded frame count/codec differs')
        expected=float(Fraction(len(sequence))/fps)
        need(abs(float(meta['format']['duration'])-expected)<=max(1/float(fps),.002),'encoded duration differs')
        movie=dict(path=str(path),sha256=sha(path),bytes=path.stat().st_size,frames=len(sequence),fps_exact=str(fps),
            expected_duration_s=expected,uniform_model_time=uniform,all_selected_snapshots=not uniform,ffprobe=meta)
        movies.append(movie);print(json.dumps(movie),flush=True)
    for item in plan['references']:need(sha(item['path'])==item['sha256'],'source/proof changed during rendering')
    for row in rows:need(sha(Path(row['source_root'])/row['file'])==row['sha256'],'source frame changed during rendering')
    need(sha(args.plan)==args.plan_sha256,'render plan changed')
    result=dict(complete=True,cpu_only=True,physical_model_actions=0,source_arrays_modified=False,physical_fields_interpolated=False,
        original_reference_preserved=True,selected_source_frames=len(rows),source_versions=splice['source_versions'],
        completion_proof=plan['completion_proof'],history=plan['history'],movies=movies,previews=previews,
        fixed_color_bounds=dict(elevation_m=[lo,hi],delta_mm=[-delta,delta],water_mm=[0,watermax]),
        peak_water_volume_m3=peakvolume,uniform_timing=dict(frames=450,fps=30,duration_s=15,model_step_s_exact=str(step),
            model_seconds_per_video_second_exact=str(step*30),final_frame_hold_s_exact='1/30',mapping=mapping),
        render_source_sha256=sha(__file__),render_plan_sha256=args.plan_sha256,python=sys.version,
        numpy=np.__version__,matplotlib=matplotlib.__version__)
    with (output/'render_receipt_LOCAL_ONLY.json').open('x') as f:json.dump(result,f,indent=2,allow_nan=False);f.write('\n')
    print(f'all six movies and {len(previews)} previews verified; no model or GPU work',flush=True)


if __name__=='__main__':main()
