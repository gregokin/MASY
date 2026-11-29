"""Read only scalar progress, process identity and movie index metadata."""
from pathlib import Path
import datetime
import json
import sys

R=Path(sys.argv[1]).resolve()
result={'utc':datetime.datetime.now(datetime.timezone.utc).isoformat()}
for name,file in [('launch',R/'launch.json'),('exit',R/'exit.json'),
                  ('progress',R/'model/progress.json'),('water_progress',R/'model/water_progress.json'),
                  ('failure',R/'model/failure.json')]:
    if file.exists():
        try:
            j=json.loads(file.read_text())
        except (ValueError,OSError):
            result[name]='being written'
            continue
        if name=='launch':
            result[name]={k:j[k] for k in ('pid','start_ticks','utc_start','physical_uuid')}
            proc=Path('/proc')/str(j['pid'])
            if proc.exists():
                try:
                    stat=(proc/'stat').read_text().rsplit(')',1)[1].split()
                    result['identity_matches']=stat[19]==j['start_ticks']
                    result['process_state']=stat[0]
                    result['rss_kib']=int(next(l for l in (proc/'status').read_text().splitlines() if l.startswith('VmRSS:')).split()[1])
                except (OSError,StopIteration): pass
            else:result['process_gone']=True
        elif name=='exit':result[name]={k:j[k] for k in ('exit_code','reaped','elapsed_s','termination_reason')}
        else:result[name]=j
history=R/'model/movie_history_LOCAL_ONLY'
if (history/'manifest.json').exists():
    try:
        m=json.loads((history/'manifest.json').read_text())
        result['movie_history']={k:m[k] for k in ('complete','frame_count','total_frame_bytes')}
        lines=(history/'index.jsonl').read_text().splitlines()
        if lines:
            row=json.loads(lines[-1])
            result['latest_frame']={k:row[k] for k in ('phase','physical_time_s','nominal_date','event_elapsed_s','accepted_days','growth_updates')}
    except (OSError,ValueError): pass
print(json.dumps(result),flush=True)
