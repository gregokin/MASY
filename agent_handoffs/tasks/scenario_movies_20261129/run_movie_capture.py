"""Owned finite-resource cold execution of the actual sealed terrain CLI."""
from pathlib import Path
import argparse,datetime,hashlib,json,os,resource,shutil,signal,subprocess,sys,time
T=Path(__file__).resolve().parent
sys.path.insert(0,'/home/okin/MASY/src')
from masy import triplet_terrain_runtime as rt
p=argparse.ArgumentParser();p.add_argument('version');p.add_argument('attempt');p.add_argument('--inputs',required=True);a=p.parse_args()
P=json.loads((T/('runtime_'+a.version)/'prepared.json').read_text());ref=P['lock']
lock=rt.verify(ref['path'],expected_sha256=ref['sha256'])
R=T/('runtime_'+a.version)/('physical_'+a.attempt);R.mkdir()
uuid=lock['qualification']['device']['physical_uuid'];assert uuid=='GPU-5c8bd3d4-2885-82c6-a0f0-ad2b7f87b871'
probe=subprocess.run(['nvidia-smi','--query-gpu=uuid,memory.used,utilization.gpu','--format=csv,noheader,nounits','--id='+uuid],capture_output=True,text=True,timeout=15)
(R/'availability_LOCAL_ONLY.txt').write_text(probe.stdout+probe.stderr)
row=probe.stdout.strip().split(',');assert probe.returncode==0 and row[0].strip()==uuid and int(row[1])<64 and int(row[2])==0, 'selectedGPU newly occupied/unavailable; no other device selected'
assert shutil.disk_usage(R).free>=2<<30
for d in ('home','tmp','cache/cupy','cache/cuda','cache/numba','cache/matplotlib'):(R/d).mkdir(parents=True,exist_ok=True)
cache_origin=Path('/home/okin/MASY/agent_handoffs/tasks/poststorm_daily_cfl_20261128/runtime_01/physical_01/cache')
for kind in ('cupy','cuda'):
 if (cache_origin/kind).exists():shutil.copytree(cache_origin/kind,R/'cache'/kind,dirs_exist_ok=True)
I=Path(a.inputs).resolve(strict=True);isha=hashlib.sha256((I/'input_manifest.json').read_bytes()).hexdigest()
assert isha=='225a0ba22876b78ec5375b3a4ca35d7be54e15a9794b6611088b53bf63488cc8', 'exact prior physical inputs required'
tool=Path(lock['objects']['masy']['path'])/'source/tools/masy_triplet.py'
cmd=['/home/okin/MAPLE/.venv/bin/python','-I','-B',str(tool),'run-terrain','--lock',ref['path'],'--lock-sha256',ref['sha256'],'--inputs',str(I),'--inputs-sha256',isha,'--output',str(R/'model'),'--run-dir',str(R),'--record-movies']
env={'PATH':'/home/okin/MAPLE/.venv/bin:/usr/bin:/bin','LC_ALL':'C.UTF-8','PYTHONDONTWRITEBYTECODE':'1'}
def limits():
 resource.setrlimit(resource.RLIMIT_CPU,(7200,7220));resource.setrlimit(resource.RLIMIT_FSIZE,(64<<20,64<<20));resource.setrlimit(resource.RLIMIT_CORE,(0,0));resource.setrlimit(resource.RLIMIT_NOFILE,(1024,1024))
rec=dict(command=cmd,environment=env,lock=ref,utc_start=datetime.datetime.now(datetime.timezone.utc).isoformat(),physical_uuid=uuid,authorization='User requests genuine 240-second storm movies and a combined wind-water-growth movie. Rerun exact accepted eight-day Moab/Jornada/10percentgrass+10percentshrub case with bounded read-only diagnostics. Prior forcing, numerical controls and completion guards unchanged. Standing permission covers free GPUs: select freshly idle physicalGPU0 UUID from sealed qualification; preserve all unrelated jobs. Rendering remains separate CPU postprocessing',source_code_only_qualified=True,model_qualification_pending=True,cache_origin=str(cache_origin),limits=dict(wall_s=7320,cpu_s=[7200,7220],rss_bytes=3<<30,driver_device_bytes=5<<30,file_bytes=64<<20,address_space='CUDA virtual reservation unbounded; actual RSS supervised'),input_manifest_sha256=isha,tool_sha256=hashlib.sha256(tool.read_bytes()).hexdigest())
shutil.copyfile(Path(__file__).resolve(),R/'controller_source.py')
rec['controller_sha256']=hashlib.sha256((R/'controller_source.py').read_bytes()).hexdigest()
start=time.monotonic();reason=None;peakrss=peakgpu=0;lastgpu=0
with (R/'stdout_LOCAL_ONLY.log').open('xb') as out,(R/'stderr_LOCAL_ONLY.log').open('xb') as err:
 child=subprocess.Popen(cmd,cwd=R,env=env,stdout=out,stderr=err,start_new_session=True,preexec_fn=limits)
 rec.update(pid=child.pid,start_ticks=Path(f'/proc/{child.pid}/stat').read_text().rsplit(')',1)[1].split()[19]);(R/'launch.json').write_text(json.dumps(rec,indent=2)+'\n');print(json.dumps({k:rec[k] for k in ('pid','start_ticks','physical_uuid','utc_start')}),flush=True)
 try:
  while child.poll() is None:
   if time.monotonic()-start>7320:reason='wall_limit';break
   if max((R/'stdout_LOCAL_ONLY.log').stat().st_size,(R/'stderr_LOCAL_ONLY.log').stat().st_size)>4<<20:reason='output_limit';break
   try:
    lines=Path(f'/proc/{child.pid}/status').read_text().splitlines();rss=int(next(x for x in lines if x.startswith('VmRSS:')).split()[1])*1024;peakrss=max(peakrss,rss)
    if rss>3<<30:reason='rss_limit';break
   except (FileNotFoundError,StopIteration):pass
   if time.monotonic()-lastgpu>2:
    lastgpu=time.monotonic();q=subprocess.run(['nvidia-smi','--query-gpu=memory.used','--format=csv,noheader,nounits','--id='+uuid],capture_output=True,text=True,timeout=10)
    if q.returncode or not q.stdout.strip().isdigit():reason='device_monitor_unavailable';break
    used=int(q.stdout.strip())*1048576;peakgpu=max(peakgpu,used)
    if used>5<<30:reason='driver_device_limit';break
   try:child.wait(timeout=.2)
   except subprocess.TimeoutExpired:pass
 except BaseException as exc:reason='monitor_exception:'+type(exc).__name__+':'+str(exc)
 finally:
  if child.poll() is None:
   os.killpg(child.pid,signal.SIGTERM)
   try:child.wait(timeout=3)
   except subprocess.TimeoutExpired:os.killpg(child.pid,signal.SIGKILL)
  code=child.wait()
rec.update(exit_code=code,reaped=True,pid_gone=not Path(f'/proc/{child.pid}').exists(),termination_reason=reason,elapsed_s=time.monotonic()-start,peak_rss_bytes=peakrss,peak_driver_device_bytes=peakgpu,utc_end=datetime.datetime.now(datetime.timezone.utc).isoformat())
(R/'exit.json').write_text(json.dumps(rec,indent=2)+'\n');print(json.dumps({k:rec[k] for k in ('exit_code','elapsed_s','reaped','termination_reason','peak_rss_bytes','peak_driver_device_bytes')}),flush=True)
raise SystemExit(code if code else (2 if reason else 0))
