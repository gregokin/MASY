"""A 15-second movie with a uniformly advancing model clock; CPU display only."""
from pathlib import Path
from fractions import Fraction
import argparse
import bisect
import hashlib
import importlib.util
import json
import os

T = Path(__file__).resolve().parent


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1 << 20),b''):
            h.update(block)
    return h.hexdigest()


def read_json(path, cap=8 << 20):
    path=Path(path)
    if path.is_symlink() or not path.is_file() or path.stat().st_size>cap:
        raise ValueError('plain bounded JSON required')
    raw=path.read_bytes()
    if len(raw)>cap:raise ValueError('JSON grew past cap')
    return json.loads(raw)


def verify_plan(path, expected):
    if sha(path)!=expected:raise ValueError('external constant-time plan hash differs')
    p=read_json(path)
    for ref in p['references']:
        if sha(ref['path'])!=ref['sha256']:raise ValueError('constant-time evidence/source changed')
    required={p[k] for k in ('guard_exit','result','previous_receipt')}
    required.add(str(Path(p['history'])/'manifest.json'))
    if not required.issubset({r['path'] for r in p['references']}):
        raise ValueError('the actual evidence paths must be hash-bound')
    return p


def exact_fraction(x):
    return f'{x.numerator}/{x.denominator}'


def main():
    ap=argparse.ArgumentParser(allow_abbrev=False)
    ap.add_argument('--plan',required=True);ap.add_argument('--plan-sha256',required=True)
    args=ap.parse_args()
    if os.environ.get('CUDA_VISIBLE_DEVICES')!='':raise ValueError('CPU-only empty CUDA list required')
    p=verify_plan(args.plan,args.plan_sha256)
    if p['fps']!=30 or p['duration_s']!=15:raise ValueError('this profile is exactly15seconds at30fps')
    fps,count=30,450
    codec_path=Path(p['codec']['path'])
    if sha(codec_path)!=p['codec']['sha256']:raise ValueError('frozen diagnostic codec changed')
    spec=importlib.util.spec_from_file_location('sealed_constant_time_codec',codec_path)
    codec=importlib.util.module_from_spec(spec);spec.loader.exec_module(codec)
    root,m,rows,mask,initial=codec.open_history(p['history'])
    if sha(root/'manifest.json')!=p['history_manifest_sha256']:
        raise ValueError('verified joined history changed')
    native=read_json(p['result'],64 << 20);guard=read_json(p['guard_exit'])
    ids=['wind_1','water_1','wind_2','water_2']
    if (any(guard.get(k) is not True for k in ('success','complete','physical_completion_claimed','sources_unchanged_at_exit'))
            or guard.get('model_exit_code')!=0 or guard.get('reaping',{}).get('verified') is not True
            or guard.get('violations')!=[] or native.get('complete') is not True
            or native.get('physical_complete') is not True
            or [e['event_id'] for e in native['accepted_events']]!=ids):
        raise ValueError('genuinely completed four-event native source required')
    boundaries=[r for r in rows if r['phase']=='boundary']
    if [r['event_id'] for r in boundaries]!=ids:raise ValueError('four accepted boundaries required')
    for row,event in zip(boundaries,native['accepted_events']):
        if row['physical_time_s_hex']!=event['clocks']['end_s_hex']:
            raise ValueError('saved boundary differs from native clock')
    previous=read_json(p['previous_receipt'])
    if (previous.get('all_movies_verified') is not True
            or previous['joined_manifest_sha256']!=p['history_manifest_sha256']):
        raise ValueError('previous complete native-frame audit required')
    times=[]
    for row in rows:
        if float(row['physical_time_s']).hex()!=row['physical_time_s_hex']:
            raise ValueError('source time/hex differs')
        times.append(Fraction.from_float(row['physical_time_s']))
    start,end=times[0],times[-1]
    if start!=0 or end<=start:raise ValueError('positive complete run from model clock0 required')
    ends=[Fraction.from_float(r['physical_time_s']) for r in boundaries]
    starts=[start]+ends[:-1]
    rain=Fraction(p['rain_duration_s'])
    if rain<=0 or any(rain>=ends[i]-starts[i] for i in (1,3)):
        raise ValueError('recorded rainfall must precede complete water recession')
    step=(end-start)/(count-1)
    mapping=[]
    for i in range(count):
        clock=start+i*step
        source_index=0 if i==0 else bisect.bisect_right(times,clock)-1
        event_index=min(bisect.bisect_right(ends,clock),3)
        phase=('wind' if event_index in (0,2) else
               'rain' if clock-starts[event_index]<rain else 'recession')
        if i==count-1:phase='final'
        row=rows[source_index]
        mapping.append(dict(video_frame=i,video_time_s_exact=exact_fraction(Fraction(i,fps)),
            model_clock_s_exact=exact_fraction(clock),model_clock_s_hex=float(clock).hex(),
            source_index=source_index,source_time_s_hex=row['physical_time_s_hex'],
            event_id=ids[event_index],phase=phase,source_sha256=row['sha256']))
    output=Path(p['output']);receipt_path=Path(p['receipt'])
    if (output.exists() or receipt_path.exists() or output.resolve().is_relative_to(root)
            or not output.parent.is_dir()):raise ValueError('fresh external movie paths required')
    import numpy as np
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.animation import FFMpegWriter
    from matplotlib.colors import SymLogNorm
    from matplotlib.ticker import ScalarFormatter
    if not FFMpegWriter.isAvailable():raise ValueError('ffmpeg unavailable')
    bounds=previous['bounds']
    fields=dict(elevation=dict(title='Total elevation (m)',cmap='terrain',vmin=bounds['elevation_m'][0],vmax=bounds['elevation_m'][1]),
        delta=dict(title='Change from initial surface (mm)',cmap='RdBu_r',vmin=bounds['delta_mm'][0],vmax=bounds['delta_mm'][1]),
        water=dict(title='Surface water depth (mm)',cmap='Blues',norm=SymLogNorm(linthresh=.01,vmin=0.,vmax=bounds['water_mm'][1])))
    fig,axes=plt.subplots(1,3,figsize=(13.2,7.2),layout='constrained')
    extent=[0,mask.shape[1]*m['dx_m'],0,mask.shape[0]*m['dx_m']]
    artists={}
    for ax,name in zip(axes,fields):
        kw=dict(fields[name]);title=kw.pop('title');ax.set_facecolor('#e9e9e9')
        artist=ax.imshow(np.ma.array(np.zeros(mask.shape),mask=~mask),origin='lower',extent=extent,interpolation='nearest',**kw)
        artists[name]=artist;ax.set(title=title,xlabel='Model X (m)',ylabel='Model Y (m)')
        cb=fig.colorbar(artist,ax=ax,shrink=.8)
        if name!='water':cb.formatter=ScalarFormatter(useOffset=False);cb.update_ticks()
    title=fig.suptitle('Wind-water-wind-water | water_2 / recession | donor-enabled water2\n'
        'Model clock 9.99999 h (99999.999 s) | saved surface 99999.999 s',fontsize=12)
    fig.supxlabel('Constant model-time rate during wind, rain and recession. Saved surfaces held; no surface interpolation.\n'
        'Water: symlog, linear below 0.01 mm. Elevation change: linear scale, referenced to initial landscape.',fontsize=8)
    fig.canvas.draw();fig.set_layout_engine('none')
    writer=FFMpegWriter(fps=fps,codec='libx264',bitrate=3000,
        extra_args=['-pix_fmt','yuv420p','-threads','1','-movflags','+faststart'])
    temp=output.with_name(output.stem+'.partial.mp4')
    if temp.exists():raise ValueError('prior partial movie exists')
    used={};cached=None
    with writer.saving(fig,str(temp),dpi=100):
        for item in mapping:
            index=item['source_index'];row=rows[index]
            if index!=cached:
                path=root/row['file']
                if sha(path)!=row['sha256']:raise ValueError('saved source frame changed')
                with np.load(path,allow_pickle=False) as data:
                    z,h=data['elevation_m'],data['water_depth_m']
                if (z.dtype!=np.float64 or h.dtype!=np.float64 or z.shape!=mask.shape or h.shape!=mask.shape
                        or not np.isfinite(z).all() or not np.isfinite(h).all() or np.any(h<0)):
                    raise ValueError('native surface fields differ from the diagnostic profile')
                for name,a in dict(elevation=z,delta=(z-initial)*1000,water=h*1000).items():
                    artists[name].set_data(np.ma.array(a,mask=~mask))
                used[index]=row['sha256'];cached=index
            clock=float.fromhex(item['model_clock_s_hex']);snapshot=row['physical_time_s']
            epoch=' | donor-enabled water2' if row.get('source_epoch')=='donor_recovery' else ''
            title.set_text(f"Wind-water-wind-water | {item['event_id']} / {item['phase']}{epoch}\n"
                f'Model clock {clock/3600:.5f} h ({clock:.3f} s) | saved surface {snapshot:.3f} s')
            writer.grab_frame()
            if item['video_frame'] in (0,count//2,count-1):
                fig.savefig(T/f"preview_{item['video_frame']:04d}_LOCAL_ONLY.png",dpi=120)
    plt.close(fig)
    verify_plan(args.plan,args.plan_sha256)
    for i,hash_value in used.items():
        if sha(root/rows[i]['file'])!=hash_value:raise ValueError('original source frame changed during rendering')
    temp.rename(output)
    rate=step*fps
    report=dict(complete=True,uniform_model_clock=True,duration_s=15,fps=fps,frames=count,
        model_start_s_hex=float(start).hex(),model_end_s_hex=float(end).hex(),
        exact_model_step_s=exact_fraction(step),exact_model_seconds_per_video_second=exact_fraction(rate),
        final_frame_hold_video_s_exact='1/30',source_selection='latest recorded snapshot at or before target clock; original initial endpoint',
        physical_fields_interpolated=False,initial_reference_preserved=True,colour_bounds=bounds,
        source_history_manifest_sha256=p['history_manifest_sha256'],source_frames_used=len(used),
        mapping=mapping,event_video_intervals=[dict(event_id=ids[i],start_s=float((starts[i]-start)/rate),end_s=float((ends[i]-start)/rate)) for i in range(4)],
        output=str(output),output_sha256=sha(output),output_bytes=output.stat().st_size,
        plan_sha256=args.plan_sha256,cpu_only=True,ffmpeg_threads=1)
    receipt_path.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({k:report[k] for k in ('complete','uniform_model_clock','duration_s','fps','frames','source_frames_used','output','output_sha256')}),flush=True)


if __name__=='__main__':main()
