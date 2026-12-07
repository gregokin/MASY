"""Bounded source-only Claude invocation, exact receipts and owned-child reaping."""
from pathlib import Path
import argparse,datetime,hashlib,json,os,signal,subprocess,time,uuid


def main(argv=None):
 p=Path(__file__).resolve().parent
 ap=argparse.ArgumentParser();ap.add_argument('role');ap.add_argument('--review',action='store_true');ap.add_argument('--limit',type=int,default=1200);ap.add_argument('--workspace');ap.add_argument('--resume');a=ap.parse_args(argv)
 cwd=p/(a.workspace or a.role+'_author');prompt=(p/(a.role+'_prompt_01.md')).read_text();sid=str(uuid.uuid4())
 labels=['Read','Glob','Grep'] if a.review else ['Read','Glob','Grep','Write','Edit'];allowed=','.join(labels)
 stamp=lambda:datetime.datetime.now(datetime.timezone.utc).isoformat()
 write=lambda name,x:(p/name).write_text(json.dumps(x,indent=2)+'\n')
 stopped=[]
 def signal_handler(signum,frame):stopped.append(signum)
 signal.signal(signal.SIGTERM,signal_handler);signal.signal(signal.SIGINT,signal_handler)
 with (p/(a.role+'_help.stdout')).open('w') as out,(p/(a.role+'_help.stderr')).open('w') as err:
  r=subprocess.run(['claude','--help'],stdout=out,stderr=err,timeout=30)
 if r.returncode!=0 or stopped:raise RuntimeError('Claude help failed or launch was cancelled')
 manifest={str(f.relative_to(cwd)):{'sha256':hashlib.sha256(f.read_bytes()).hexdigest(),'bytes':f.stat().st_size} for f in sorted(cwd.rglob('*')) if f.is_file()}
 write(a.role+'_submitted.json',{'utc':stamp(),'scope':str(cwd),'files':manifest,'prompt_sha256':hashlib.sha256(prompt.encode()).hexdigest(),'allowed_tools':labels,'saved_simulation_payloads':False})
 cmd=['claude','--effort','medium','--print','--safe-mode','--permission-mode','default' if a.review else 'acceptEdits','--permission-prompts','none','--output-format','json','--session-id',sid,'--tools',allowed,'--allowedTools',allowed,'--strict-mcp-config','--mcp-config','{"mcpServers":{}}','--append-system-prompt','Bounded source-only task in cwd. No shell, agents, execution, installations, outside files or saved model datasets. Obey the listed writable scope.','--',prompt]
 if a.resume:cmd=cmd[:-2]+['--resume',a.resume,'--fork-session','--',prompt]
 rec={'session_id':sid,'command':cmd[:-1]+['<prompt exact SHA recorded>'],'cwd':str(cwd),'utc_start':stamp(),'wall_limit_s':a.limit,'stdout':a.role+'_stdout.json','stderr':a.role+'_stderr.log','source_only':True}
 start=time.monotonic();child=None;code=None;reason=None
 try:
  with (p/rec['stdout']).open('x') as out,(p/rec['stderr']).open('x') as err:
   if stopped:raise RuntimeError('source-only review launch cancelled')
   child=subprocess.Popen(cmd,cwd=cwd,stdout=out,stderr=err,start_new_session=True)
   rec.update(pid=child.pid,start_ticks=Path(f'/proc/{child.pid}/stat').read_text().rsplit(')',1)[1].split()[19],status='running');write(a.role+'_launch.json',rec)
   print(json.dumps({k:rec[k] for k in ('session_id','pid','start_ticks','status')}),flush=True)
   while child.poll() is None:
    if stopped:reason='source_review_cancelled'
    if time.monotonic()-start>a.limit:reason='wall_limit'
    if (p/rec['stdout']).stat().st_size>32<<20 or (p/rec['stderr']).stat().st_size>4<<20:reason='output_limit'
    if reason:break
    try:child.wait(timeout=1)
    except subprocess.TimeoutExpired:pass
 except BaseException:
  reason=reason or 'source_review_launcher_exception'
  raise
 finally:
  if child is not None:
   # This is a SOURCE-ONLY review process, never a model or physical state.
   # Termination/reaping is intentional on cancellation/limit/failure.
   if child.poll() is None:
    os.killpg(child.pid,signal.SIGTERM)
    try:child.wait(timeout=5)
    except subprocess.TimeoutExpired:
     os.killpg(child.pid,signal.SIGKILL)
   code=child.wait()
   rec.update(status='closed',exit_code=code,reaped=True,wall_s=time.monotonic()-start,termination_reason=reason,received_signals=stopped,utc_end=stamp())
   write(a.role+'_launch.json',rec)
   print(json.dumps({k:rec[k] for k in ('status','exit_code','reaped','wall_s','termination_reason')}),flush=True)
 return int(code) if not reason and code is not None else 2


if __name__=='__main__':raise SystemExit(main())
