"""Compare completed native runs and render saved null-case diagnostics; CPU only."""
from pathlib import Path
from fractions import Fraction
import argparse
import bisect
import csv
import hashlib
import importlib.util
import json
import math
import os

T=Path(__file__).resolve().parent
EVENTS=['wind_1','water_1','wind_2','water_2']


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for data in iter(lambda:f.read(1 << 20),b''):h.update(data)
    return h.hexdigest()


def read_json(path,cap=8 << 20):
    p=Path(path)
    if p.is_symlink() or not p.is_file() or p.stat().st_size>cap:raise ValueError('plain bounded JSON required')
    raw=p.read_bytes()
    if len(raw)>cap:raise ValueError('metadata grew past cap')
    return json.loads(raw)


def verify_plan(path,expected):
    if sha(path)!=expected:raise ValueError('external postprocessing plan changed')
    p=read_json(path)
    required={p[k] for k in ('a_result','a_guard','b_result','b_guard','a_baseline','a_previous_receipt','a_clock_receipt','a_original_setup','b_setup')}
    required.update(str(Path(p[k])/'manifest.json') for k in ('a_history','b_history'))
    if not required.issubset({r['path'] for r in p['references']}):raise ValueError('actual input paths need hash-bound evidence')
    for ref in p['references']:
        if sha(ref['path'])!=ref['sha256']:raise ValueError('postprocessing evidence/source changed')
    return p


def require_complete(result,guard,lock_hash,input_hash):
    if (any(guard.get(k) is not True for k in ('success','complete','physical_completion_claimed','sources_unchanged_at_exit'))
            or guard.get('model_exit_code')!=0 or guard.get('reaping',{}).get('verified') is not True
            or guard.get('violations')!=[] or result.get('complete') is not True or result.get('physical_complete') is not True
            or result.get('movie_history_complete') is not True or [r['event_id'] for r in result['accepted_events']]!=EVENTS
            or result['source_lock']['lock_sha256']!=lock_hash or result['input_manifest_sha256']!=input_hash
            or result['sediment_budget']['closes_within_native_bounds'] is not True):
        raise ValueError('genuine accepted source-bound full scenario completion required')


def exact(x):return f'{x.numerator}/{x.denominator}'


def single_class(values):
    if not isinstance(values,list) or len(values)!=1:raise ValueError('this comparison requires one sediment class')
    if not math.isfinite(float(Fraction(values[0]))):raise ValueError('nonfinite native class accounting')
    return values[0]


def require_water_audits(result,events,rain_duration_s):
    water=result['water']
    if (list(water['per_event'])!=events or [o['event_id'] for o in water['occurrences']]!=events):raise ValueError('native water epoch/events differ')
    total=single_class(water['cumulative']['sediment_export_by_class_kg'])
    if Fraction(total)!=Fraction(single_class(water['cumulative']['sediment_export_by_class_kg_exact'])):raise ValueError('native cumulative exact tally differs')
    exports=[]
    for occ in water['occurrences']:
        audit=occ['native_audit'];sed=audit['sediment']
        export=single_class(water['per_event'][occ['event_id']]['sediment_export_by_class_kg'])
        residual=single_class(sed['class_closure_residual_kg'])
        if (audit['water']['closes'] is not True or sed['closes'] is not True or audit['quiet']['ready'] is not True
                or abs(residual)>sed['class_closure_bound_kg'] or export<0
                or export!=single_class(occ['sediment_export_by_class_kg'])
                or export!=single_class(sed['export_wet_kg'])+single_class(sed['export_splash_kg'])):raise ValueError('native water occurrence is not accepted/closed')
        clocks=occ['clocks']
        if any(float(clocks[k]).hex()!=clocks[k+'_hex'] for k in ('start_s','end_s')):raise ValueError('native water clock hex differs')
        if Fraction.from_float(float.fromhex(occ['rain_end_s_hex']))-Fraction.from_float(clocks['start_s'])!=Fraction(rain_duration_s):raise ValueError('native rain duration differs from caption')
        exports.append(export)
    if sum(Fraction(v) for v in exports)!=Fraction(single_class(water['cumulative']['sediment_export_by_class_kg_exact'])):raise ValueError('native per-event export sum differs')
    return exports


def main():
    ap=argparse.ArgumentParser(allow_abbrev=False);ap.add_argument('--plan',required=True);ap.add_argument('--plan-sha256',required=True);args=ap.parse_args()
    if os.environ.get('CUDA_VISIBLE_DEVICES')!='':raise ValueError('CPU postprocessing requires empty CUDA list')
    p=verify_plan(args.plan,args.plan_sha256)
    if sha(p['codec']['path'])!=p['codec']['sha256']:raise ValueError('frozen diagnostic codec changed')
    spec=importlib.util.spec_from_file_location('sealed_pair_codec',p['codec']['path']);codec=importlib.util.module_from_spec(spec);spec.loader.exec_module(codec)
    import numpy as np
    a=read_json(p['a_result'],64 << 20);b=read_json(p['b_result'],64 << 20)
    require_complete(a,read_json(p['a_guard']),p['a_lock_sha256'],p['a_input_sha256'])
    require_complete(b,read_json(p['b_guard']),p['b_lock_sha256'],p['b_input_sha256'])
    if b['scenario_kind']!='null' or b['sediment_budget']['covers_full_prefix'] is not True:raise ValueError('B must be the original full null run')
    if a['sediment_budget']['covers_full_prefix'] is not False:raise ValueError('A must retain its recovered water2-only accounting epoch')
    [aw2]=require_water_audits(a,['water_2'],p['rain_duration_s'])
    b_exports=require_water_audits(b,['water_1','water_2'],p['rain_duration_s'])
    ar,am,arows,mask,initial=codec.open_history(p['a_history']);br,bm,brows,bmask,binitial=codec.open_history(p['b_history'])
    a_setup=read_json(p['a_original_setup']);b_setup=read_json(p['b_setup'])
    if (not np.array_equal(mask,bmask) or initial.tobytes()!=binitial.tobytes() or am['dx_m']!=bm['dx_m']
            or p['initial_holder_digest']!=b['initial_full_holder_digest']['sha256']
            or p['initial_holder_digest']!=a_setup['initial_full_holder_digest']['sha256']
            or a_setup['soil_config_sha256']!=b_setup['soil_config_sha256']):raise ValueError('A/B initial landscape/soil differs')
    for rows,result in ((arows,a),(brows,b)):
        boundaries=[r for r in rows if r['phase']=='boundary']
        if ([r['event_id'] for r in boundaries]!=EVENTS or rows[0]['physical_time_s']!=0
                or rows[-1]['physical_time_s_hex']!=result['accepted_events'][-1]['clocks']['end_s_hex']):raise ValueError('history does not cover all accepted events')
        for row,event in zip(boundaries,result['accepted_events']):
            if row['physical_time_s_hex']!=event['clocks']['end_s_hex']:raise ValueError('history/native boundary clock differs')
        if any(float(r['physical_time_s']).hex()!=r['physical_time_s_hex'] for r in rows):raise ValueError('history time/hex differs')
    baseline=read_json(p['a_baseline'])
    for ref in baseline['evidence']:
        if sha(ref['path'])!=ref['sha256']:raise ValueError('A historical mass-balance evidence changed')
    inv=baseline['source_inventories_kg'];aw1=inv['wind_1']-inv['water_1']
    if (baseline['first_water']['direct_outlet_tally_available'] is not False
            or aw1!=baseline['first_water']['estimated_export_kg']
            or aw2!=baseline['second_water']['export_kg']):raise ValueError('A estimate/direct epoch qualification differs')
    a_exports=[aw1,aw2]
    total_a=sum(a_exports);total_b=sum(b_exports);difference=total_a-total_b;relative=difference/total_b*100
    common=read_json(p['a_previous_receipt'])['bounds']
    if read_json(p['a_previous_receipt'])['joined_manifest_sha256']!=sha(ar/'manifest.json'):raise ValueError('A scale/history binding differs')
    def frame(root,row):
        path=root/row['file']
        if sha(path)!=row['sha256']:raise ValueError('native diagnostic frame changed')
        with np.load(path,allow_pickle=False) as f:z,h=f['elevation_m'],f['water_depth_m']
        if (z.dtype!=np.float64 or h.dtype!=np.float64 or z.shape!=mask.shape or h.shape!=mask.shape
                or not np.isfinite(z).all() or not np.isfinite(h).all() or np.any(h<0)):raise ValueError('native diagnostic fields differ')
        return z,h
    lo,hi,delta,water=math.inf,-math.inf,1e-6,1e-6
    for row in brows:
        z,h=frame(br,row);lo=min(lo,float(z[mask].min()));hi=max(hi,float(z[mask].max()));delta=max(delta,float(np.abs((z-initial)[mask]).max())*1000);water=max(water,float(h[mask].max())*1000)
    own=dict(elevation_m=[lo,hi],delta_mm=[-delta,delta],water_mm=[0.,water])
    if delta>=1.0:raise ValueError('sub-millimetre caption does not match measured null-scenario change')
    if (lo<common['elevation_m'][0] or hi>common['elevation_m'][1] or delta>common['delta_mm'][1]
            or water>common['water_mm'][1]):raise ValueError('B exceeds A colour envelope; do not clip silently')
    output=Path(p['output']);comparison=Path(p['comparison_output'])
    if output.exists() or comparison.exists():raise ValueError('fresh postprocessing output directories required')
    for dest in (output,comparison):
        if any(dest.resolve().is_relative_to(root) for root in (ar,br)):raise ValueError('output overlaps native history')
        dest.mkdir()
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.animation import FFMpegWriter
    from matplotlib.colors import SymLogNorm
    from matplotlib.ticker import ScalarFormatter
    if not FFMpegWriter.isAvailable():raise ValueError('ffmpeg unavailable')
    extent=[0,mask.shape[1]*bm['dx_m'],0,mask.shape[0]*bm['dx_m']]
    def styles(bounds):
        return dict(elevation=dict(title='Total elevation (m)',cmap='terrain',vmin=bounds['elevation_m'][0],vmax=bounds['elevation_m'][1]),
            delta=dict(title='Change from initial surface (mm)',cmap='RdBu_r',vmin=bounds['delta_mm'][0],vmax=bounds['delta_mm'][1]),
            water=dict(title='Surface water depth (mm)',cmap='Blues',norm=SymLogNorm(linthresh=.01,vmin=0.,vmax=bounds['water_mm'][1])))
    def figure(names,bounds,shape=None):
        fig,axs=plt.subplots(1,len(names),figsize=shape or ((13.2,7.2) if len(names)>1 else (7.2,8.2)),squeeze=False,layout='constrained');artists=[]
        for ax,name in zip(axs[0],names):
            kw=dict(styles(bounds)[name]);title=kw.pop('title');ax.set_facecolor('#e9e9e9')
            im=ax.imshow(np.ma.array(np.zeros(mask.shape),mask=~mask),origin='lower',extent=extent,interpolation='nearest',**kw);artists.append((name,im))
            ax.set(title=title,xlabel='Model X (m)',ylabel='Model Y (m)');cb=fig.colorbar(im,ax=ax,shrink=.8)
            if name!='water':cb.formatter=ScalarFormatter(useOffset=False);cb.update_ticks()
        return fig,artists
    clock=read_json(p['a_clock_receipt']);axis_end=Fraction.from_float(float.fromhex(clock['model_end_s_hex']));times=[Fraction.from_float(r['physical_time_s']) for r in brows];b_end=times[-1]
    if (clock['source_history_manifest_sha256']!=sha(ar/'manifest.json')
            or clock['model_end_s_hex']!=arows[-1]['physical_time_s_hex']):raise ValueError('common clock receipt does not bind this A history')
    if axis_end<b_end:raise ValueError('common A axis cannot truncate B')
    expected_step=Fraction(clock['exact_model_step_s']);constant=[]
    if any(float(e['clocks']['end_s']).hex()!=e['clocks']['end_s_hex'] for e in b['accepted_events']):raise ValueError('native boundary time/hex differs')
    boundaries=[Fraction.from_float(e['clocks']['end_s']) for e in b['accepted_events']];starts=[Fraction(0)]+boundaries[:-1]
    for i in range(450):
        target=i*axis_end/449
        if target!=i*expected_step:raise ValueError('A/B common model-time axes differ')
        index=0 if i==0 else bisect.bisect_right(times,target)-1
        completed=target>=b_end;event=min(bisect.bisect_right(boundaries,target),3)
        phase='complete' if completed else 'null' if event in (0,2) else 'rain' if target-starts[event]<Fraction(p['rain_duration_s']) else 'recession'
        constant.append(dict(index=index,clock_exact=exact(target),event=EVENTS[event],phase=phase,completed=completed))
    receipts=[];jobs=[(('elevation',),'total_elevation',common,False),(('delta',),'delta_elevation_common_scale',common,False),
        (('water',),'water_depth',common,False),(('elevation','delta','water'),'triptych',common,False),
        (('delta',),'delta_elevation_own_scale',own,False),(('elevation','delta','water'),'triptych_15s_common_model_time',common,True)]
    for names,label,bounds,uniform in jobs:
        fig,artists=figure(names,bounds);title=fig.suptitle('Null-water-null-water | water_2 / recession\nCommon model-time axis 9.99999 h | saved surface 99999.999 s',fontsize=12)
        note=('Uniform model-time axis shared with wind case; final state held after null case completes.' if uniform else 'Saved native snapshots; equal playback per frame, variable model-time increments.')
        scale_note='Null-case delta scale; not the wind-case delta scale.' if label=='delta_elevation_own_scale' else 'Same colour scales as wind case; null-case changes are smaller than 1 mm.'
        fig.supxlabel(note+'\n'+scale_note+' Water: symlog, linear below 0.01 mm. No surface interpolation.',fontsize=8)
        fig.canvas.draw();fig.set_layout_engine('none');fps=30 if uniform else 6;sequence=constant if uniform else [dict(index=i,clock_exact=exact(times[i]),event=row['event_id'],phase=row['phase']) for i,row in enumerate(brows)]
        path=output/('null_water_null_water_'+label+'.mp4');writer=FFMpegWriter(fps=fps,codec='libx264',bitrate=3000,extra_args=['-pix_fmt','yuv420p','-threads','1','-movflags','+faststart']);cached=None
        with writer.saving(fig,str(path),dpi=100):
            for n,item in enumerate(sequence):
                i=item['index'];row=brows[i]
                if i!=cached:
                    z,h=frame(br,row);values=dict(elevation=z,delta=(z-initial)*1000,water=h*1000)
                    for name,im in artists:im.set_data(np.ma.array(values[name],mask=~mask))
                    cached=i
                event=(item['event'] or ('final landscape' if item['phase']=='final' else 'initial landscape')).replace('wind_','null_')
                target=float(Fraction(item['clock_exact']));prefix='Common clock' if uniform else 'Model time'
                phase='null' if item['phase']=='wind' else item['phase']
                title.set_text(f"Null-water-null-water | {event} / {phase}\n{prefix} {target/3600:.5f} h | saved surface {row['physical_time_s']:.3f} s")
                writer.grab_frame()
                if label=='triptych' and n in (0,len(sequence)-1):fig.savefig(output/f'null_water_null_water_{"initial" if n==0 else "final"}.png',dpi=120)
        plt.close(fig);receipts.append(dict(path=str(path),frames=len(sequence),fps=fps,duration_s=len(sequence)/fps,sha256=sha(path),bytes=path.stat().st_size,common_scales=label!='delta_elevation_own_scale',uniform_model_clock=uniform));print(json.dumps(receipts[-1]),flush=True)
    with (comparison/'sediment_export_comparison.csv').open('x',newline='') as f:
        w=csv.writer(f);w.writerow(['scenario','water1_kg','water1_basis','water2_kg','total_water_export_kg','total_basis'])
        w.writerow(['wind-water-wind-water',aw1,'saved native inventory loss estimate',aw2,total_a,'estimated first event plus native recovered second event'])
        w.writerow(['null-water-null-water',*([b_exports[0],'native outlet tally',b_exports[1],total_b,'native outlet tallies'])])
    report=dict(complete=True,comparison=dict(a_water1_estimate_kg=aw1,a_water2_native_kg=aw2,a_total_estimate_kg=total_a,b_water1_native_kg=b_exports[0],b_water2_native_kg=b_exports[1],b_total_native_kg=total_b,a_minus_b_kg=difference,a_percent_difference_relative_to_b=relative),
        initial_full_holder_digest=p['initial_holder_digest'],first_A_outlet_tally_retained=False,
        qualification='A first storm is a mass-balance estimate; pinned source versions/donor settings differ; attribution to wind is limited.',
        version_locks=dict(a_original=p['a_original_lock_sha256'],a_recovered=p['a_lock_sha256'],b=p['b_lock_sha256']),
        common_bounds=common,b_own_bounds=own,b_native_clock_end_hex=float(b_end).hex(),common_clock_end_hex=float(axis_end).hex(),constant_mapping=constant,
        output_receipts=receipts,source_histories_unchanged=True,case_inputs_unchanged=True,model_run_performed=False,source_plan_sha256=args.plan_sha256)
    fig,ax=plt.subplots(figsize=(8,6),layout='constrained');positions=np.arange(2)
    first=ax.bar(positions,[aw1,b_exports[0]],label='Water 1');first[0].set_hatch('//')
    ax.bar(positions,[aw2,b_exports[1]],bottom=[aw1,b_exports[0]],label='Water 2')
    ax.set(xticks=positions,xticklabels=['Wind-water-\nwind-water','Null-water-\nnull-water'],ylabel='Waterborne sediment export (kg)',title='Completed scenario outputs')
    for x,y in zip(positions,[total_a,total_b]):ax.text(x,y+max(total_a,total_b)*.01,('~' if x==0 else '')+f'{y:.3f} kg',ha='center')
    from matplotlib.patches import Patch
    handles,labels=ax.get_legend_handles_labels();handles[0]=Patch(facecolor=first[1].get_facecolor())
    ax.set_ylim(0,max(total_a,total_b)*1.2);ax.legend(handles,labels);fig.supxlabel('Hatched first wind-case storm: inventory estimate.\nPinned source versions and donor settings differ between runs.',fontsize=9);fig.savefig(comparison/'sediment_export_comparison.png',dpi=150);plt.close(fig)
    fig,axs=plt.subplots(2,3,figsize=(13.2,11),layout='constrained')
    for row_axes,root,rows,case in zip(axs,(ar,br),(arows,brows),('Wind-water-wind-water','Null-water-null-water')):
        z,h=frame(root,rows[-1]);values=dict(elevation=z,delta=(z-initial)*1000,water=h*1000)
        for ax,name in zip(row_axes,('elevation','delta','water')):
            kw=dict(styles(common)[name]);heading=kw.pop('title');ax.set_facecolor('#e9e9e9');im=ax.imshow(np.ma.array(values[name],mask=~mask),origin='lower',extent=extent,interpolation='nearest',**kw);cb=fig.colorbar(im,ax=ax,shrink=.8)
            if name!='water':cb.formatter=ScalarFormatter(useOffset=False);cb.update_ticks()
            ax.set(title=case+'\n'+heading,xlabel='Model X (m)',ylabel='Model Y (m)')
    fig.suptitle('Final accepted surfaces at each run\'s own completion time; common colour scales',fontsize=12);fig.supxlabel('Same initial landscape. Different pinned source versions/donor settings. Delta referenced to original surface.',fontsize=9);fig.savefig(comparison/'final_surfaces_common_scale.png',dpi=120);plt.close(fig)
    ordering='less' if difference<0 else 'more' if difference>0 else 'the same amount'
    finding=('is not supported by these two outputs' if difference<=0 else 'has the expected ordering in these two outputs')
    text=f'''# Sediment export comparison

Both four-event scenarios completed and were successfully reaped. Accepted native water/sediment audits are retained for the recovered wind-case water2 and both null-case storms; the first wind-case storm's original audit was not retained.

| Scenario | Water 1 (kg) | Water 2 (kg) | Total water export (kg) |
|---|---:|---:|---:|
| Wind-water-wind-water | ~{aw1:.6f} (inventory estimate) | {aw2:.6f} | ~{total_a:.6f} |
| Null-water-null-water | {b_exports[0]:.6f} | {b_exports[1]:.6f} | {total_b:.6f} |

The wind case exported about {abs(difference):.3f} kg ({abs(relative):.1f}%) {ordering} than the null case in this pair. The hypothesis of higher export after wind {finding}.

The first wind-case outlet tally was not retained. Its estimate comes from saved native sediment inventories at accepted boundaries; failed water2 attempts are excluded. The recovered water2 tally is added once. The requested newer integration source set was used for the null scenario, and donor settings differ for the first storm, limiting attribution of the difference to wind alone. No scenario was rerun or retuned.

All movies use the original mask and initial elevation reference. Common colours match the wind movies; the separately named own-scale delta movie resolves the null case's sub-millimetre changes. The 15-second movie shares the wind case's model-time axis and holds the null case's final state after its earlier physical completion. Native fields are never interpolated.
'''
    (comparison/'comparison_report.md').write_text(text)
    verify_plan(args.plan,args.plan_sha256)
    codec.open_history(p['a_history']);codec.open_history(p['b_history'])
    (comparison/'comparison_receipt.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(dict(complete=True,comparison=report['comparison'],movies=len(receipts))),flush=True)


if __name__=='__main__':main()
