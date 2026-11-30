"""A local, self-contained viewing page for already verified movie files."""
from pathlib import Path
import argparse
import html
import json

p=argparse.ArgumentParser();p.add_argument('directory');a=p.parse_args()
D=Path(a.directory).resolve()
audit=json.loads((D/'independent_media_audit.json').read_text())
if audit.get('passed') is not True:
    raise ValueError('verified movie outputs required')
receipt=json.loads((D/'render_receipt.json').read_text())
names={'combined_wind_water_growth.mp4':'Combined wind, water and vegetation',
       'storm_water.mp4':'Storm surface water',
       'storm_bed_change.mp4':'Storm net bed change',
       'storm_soil_water.mp4':'Storm stored soil water: three layers'}
movies={m['file']:m for m in receipt['movies']}
cards=[]
for name,title in names.items():
    if name not in movies or not (D/name).is_file():
        raise ValueError('missing verified movie: '+name)
    m=movies[name]
    cards.append(f'<article><h2>{html.escape(title)}</h2>'
        f'<video controls preload="metadata" playsinline src="{name}"></video>'
        f'<p>{m["recorded_frames"]} recorded states · {m["nominal_duration_s"]:.1f} s video '
        f'· <a href="{name}" download>Download MP4</a></p></article>')
body='''<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>MAPLE–SYRUP–LEAF scenario movies</title>
<style>body{font:16px/1.5 system-ui,sans-serif;margin:2rem auto;padding:0 1rem;max-width:1400px;color:#183126;background:#f4f6f3}h1{line-height:1.2}main{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,560px),1fr));gap:1.2rem}article{background:white;border:1px solid #d8dfd9;border-radius:12px;padding:1rem}h2{font-size:1.2rem;margin:0 0 .7rem}video{width:100%;max-height:75vh;background:#18211d}a{color:#176142}article p{font-size:.9rem;color:#46564a}img{max-width:100%;height:auto}</style>
<h1>MAPLE–SYRUP–LEAF scenario movies</h1>
<p>Moab–Jornada hybrid case: eight nominal days, two wind events, small-rain recharge,
the 240-second storm and its recession, daily water use and weekly vegetation growth.</p>
<p>These are recorded native model states. Video time uses variable compression;
phase labels and native elapsed times are shown. No states are interpolated.</p><main>
'''+''.join(cards)+'''</main><h2>Recorded keyframes</h2>
<p><a href="contact_sheet.png">Open contact sheet</a> ·
<a href="render_receipt.json">Render receipt</a> ·
<a href="independent_media_audit.json">Media verification</a></p>
<a href="contact_sheet.png"><img src="contact_sheet.png" alt="Actual initial, wind, rain, recession, growth and final model snapshots"></a></html>'''
target=D/'index.html'
if target.exists():raise FileExistsError(target)
target.write_text(body)
print(target)
