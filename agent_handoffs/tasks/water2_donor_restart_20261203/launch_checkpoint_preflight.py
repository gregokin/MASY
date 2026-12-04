"""Bounded genuine cold-worker restore check; explicitly no physical events."""
from pathlib import Path
import os,sys,subprocess,time,signal,json,hashlib,datetime
T=Path(__file__).resolve().parent
sys.path.insert(0,'/home/okin/MASY/src')
from masy import triplet_terrain_runtime as rt
ref=json.loads((T/'runtime_01/prepared.json').read_text())['lock']
rt.verify(ref['path'],expected_sha256=ref['sha256'])
kind=sys.argv[1]
R=T/(kind+'_preflight_01_LOCAL_ONLY')
R.mkdir()
for name in ('home','tmp','cache'): (R/name).mkdir()
selected=T.parent/'paired_rotated_crop_runs_20261201/inputs_wind_02_LOCAL_ONLY'
input_sha=hashlib.sha256((selected/'input_manifest.json').read_bytes()).hexdigest()
args=['--inputs',str(selected),'--inputs-sha256',input_sha,'--output',str(R/'model'),'--run-dir',str(R),'--failure-diagnostics','--detailed-water-diagnostics','--hydraulic-limiter','donor','--checkpoint-only']
if kind=='legacy_wind2':
 evidence=json.loads((T.parent/'accepted_boundary_restart_20261202/legacy_wind2_evidence_reference_LOCAL_ONLY.json').read_text())
 args+=['--legacy-wind2-evidence',evidence['path'],'--legacy-wind2-evidence-sha256',evidence['sha256']]
elif kind=='fresh_restart':
 evidence=json.loads((T/'legacy_wind2_preflight_01_LOCAL_ONLY/model/last_checkpoint.json').read_text())
 args+=['--restart-from',evidence['path'],'--restart-sha256',evidence['sha256']]
else:raise ValueError(kind)
spec=rt.bootstrap_spec(ref['path'],expected_sha256=ref['sha256'],run_dir=str(R),entrypoint='masy.paired_terrain_runner:main',argv=args)
assert spec['env']['CUDA_VISIBLE_DEVICES']=='GPU-b02858c1-29c3-9ea9-33b1-831c33f8cf75'
env={**spec['env'],'OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1','PYTHONUNBUFFERED':'1','PYTHONFAULTHANDLER':'1'}
start=time.monotonic();stamp=lambda:datetime.datetime.now(datetime.timezone.utc).isoformat()
record=dict(utc_start=stamp(),command=spec['argv'],environment=env,lock=ref,checkpoint_only=True,scope='original accepted wind2 recovery or fresh-process restore; no transport',wall_limit_s=900,host_rss_limit_bytes=6<<30,physical_uuid=env['CUDA_VISIBLE_DEVICES'])
with (R/'stdout_LOCAL_ONLY.log').open('x') as stdout,(R/'stderr_LOCAL_ONLY.log').open('x') as stderr:
 child=subprocess.Popen(spec['argv'],env=env,stdout=stdout,stderr=stderr,start_new_session=True)
 record.update(pid=child.pid,start_ticks=Path(f'/proc/{child.pid}/stat').read_text().rsplit(')',1)[1].split()[19],status='running')
 (R/'launch_LOCAL_ONLY.json').write_text(json.dumps(record,indent=2)+'\n')
 print(json.dumps({k:record[k] for k in ('pid','start_ticks','status','checkpoint_only')}),flush=True)
 reason=None
 while child.poll() is None:
  if time.monotonic()-start>record['wall_limit_s']:reason='wall_limit'
  try:
   rss=int(Path(f'/proc/{child.pid}/statm').read_text().split()[1])*os.sysconf('SC_PAGE_SIZE')
   if rss>record['host_rss_limit_bytes']:reason='host_rss_limit'
  except (FileNotFoundError,ProcessLookupError):pass
  if (R/'stdout_LOCAL_ONLY.log').stat().st_size>8<<20 or (R/'stderr_LOCAL_ONLY.log').stat().st_size>8<<20:reason='log_limit'
  if reason:
   os.killpg(child.pid,signal.SIGTERM)
   try:child.wait(timeout=5)
   except subprocess.TimeoutExpired:os.killpg(child.pid,signal.SIGKILL)
   break
  try:child.wait(timeout=1)
  except subprocess.TimeoutExpired:pass
 code=child.wait()
record.update(utc_end=stamp(),status='closed',exit_code=code,reaped=True,wall_s=time.monotonic()-start,termination_reason=reason)
(R/'launch_LOCAL_ONLY.json').write_text(json.dumps(record,indent=2)+'\n')
print(json.dumps({k:record[k] for k in ('status','exit_code','reaped','wall_s','termination_reason')}),flush=True)
if code==0:
 out=json.loads((R/'model/checkpoint_only.json').read_text())
 assert out['physical_event_executed'] is False and out['next_event']=='water_2' and out['next_event_index']==3 and out['time_s_hex']=='0x1.0b8e666666664p+14'
 print(json.dumps({k:out[k] for k in ('time_s_hex','next_event_index','next_event','physical_event_executed','checkpoint')}),flush=True)
raise SystemExit(code)
