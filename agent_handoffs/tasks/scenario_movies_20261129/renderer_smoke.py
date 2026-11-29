"""Illustrative generated frames only; encode/decode all four movie products."""
from pathlib import Path
import json
import os
import subprocess
import sys

T = Path(__file__).resolve().parent
sys.path.insert(0, str(T.parents[2]/'src'))
os.environ['MPLCONFIGDIR'] = str(T/'smoke_cache/matplotlib')
import numpy as np
from masy.movie_capture import MovieHistory

Y,X = np.indices((16,16))
mask = (X+Y > 3) & (X+Y < 29)
z = 100.+.02*Y-.03*X
h = MovieHistory(T/'synthetic_history_LOCAL_ONLY', mask, .25, .25,
    provenance={'source_lock_sha256': '0'*64, 'input_manifest_sha256': '1'*64})
sequence = [(0.,'initial',0,0), (0.,'wind_start',0,0), (.5,'wind_end',0,0),
    (86400.5,'day_end',1,0),(172800.5,'water_start',2,0),
    (172802.5,'rain',2,0),(172804.5,'rain',2,0),(172814.5,'recession',2,0),
    (172815.5,'water_end',2,0),(259215.5,'day_end',3,0),
    (259215.5,'wind_start',3,0),(259216.,'wind_end',3,0),
    (606016.,'day_end',7,1),(692416.,'final',8,1)]
for i,(t,phase,days,growth) in enumerate(sequence):
    during = phase in ('water_start','rain','recession','water_end')
    bio = np.where(mask & (X%3 == 0), .1*(1.+growth*.01), 0.).astype(np.float64)
    water = np.where(mask, .01*np.exp(-((X-8)**2+(Y-8)**2)/20.)*min(i/6,1.), 0.)
    h.append(elevation_m=(z+mask*(i*.00001)*np.cos(X)).astype(np.float64),
        water_depth_m=water, soil_water_m=np.stack([np.where(mask, .01+j*.002+i*.00001, 0.) for j in range(3)]),
        biomass_kg_m2=bio, metadata=dict(physical_time_s=t, phase=phase,
            nominal_date=f'2030-06-{min(days+1,8):02d}', event_id=1 if during else None,
            event_elapsed_s=t-172800.5 if during else None,
            rain_end_elapsed_s=4. if during else None, accepted_days=days,
            growth_updates=growth, total_biomass_kg=float(bio.sum()*.25**2)))
h.close()
command=[sys.executable,'-B',str(T.parents[2]/'tools/render_scenario_movies.py'),
         str(h.path),str(T/'synthetic_render_LOCAL_ONLY')]
done=subprocess.run(command,capture_output=True,text=True,timeout=120)
(T/'renderer_smoke.stdout').write_text(done.stdout)
(T/'renderer_smoke.stderr').write_text(done.stderr)
assert done.returncode == 0, done.stderr
receipt=json.loads((T/'synthetic_render_LOCAL_ONLY/render_receipt.json').read_text())
print(json.dumps({'passed':True,'synthetic_only':True,'movie_count':len(receipt['movies'])}),flush=True)
