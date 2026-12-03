"""One bounded source-only Claude review after its observed quota reset.

Codex preauthorizes only the exact already-tested candidate if the independent
review accepts it with no findings. Every uncertain/refused path stops. No code
is edited, no new source version is selected, and no previous event is run.
"""
from pathlib import Path
import argparse,datetime,hashlib,json,os,signal,subprocess,sys,time,uuid

T=Path(__file__).resolve().parent
STATE=T/'automatic_state_LOCAL_ONLY.json'
CANCEL=T/'CANCEL_AUTOMATIC_RESTART'
STOP_SIGNALS=[]

def stopped():return bool(STOP_SIGNALS) or CANCEL.exists()
def signal_handler(signum,frame):STOP_SIGNALS.append(signum)


def stamp():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def sha(path):
 h=hashlib.sha256()
 with Path(path).open('rb') as handle:
  first=os.fstat(handle.fileno())
  while data:=handle.read(1<<20):h.update(data)
  last=os.fstat(handle.fileno())
  if (first.st_dev,first.st_ino,first.st_size,first.st_mtime_ns,first.st_ctime_ns)!=(last.st_dev,last.st_ino,last.st_size,last.st_mtime_ns,last.st_ctime_ns):raise ValueError('file changed during hash: '+str(path))
 return h.hexdigest()
def write(path,value):
 tmp=Path(str(path)+'.tmp')
 tmp.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n');os.replace(tmp,path)



def commit_owned_docs(repo,branch,expected_parent,paths):
 """Isolated-index commit; CAS only the exact approved parent, keep user index."""
 repo=Path(repo);relative=[str(Path(p).resolve().relative_to(repo.resolve())) for p in paths]
 head_ref=subprocess.check_output(['git','symbolic-ref','--quiet','HEAD'],cwd=repo,text=True).strip()
 if head_ref!='refs/heads/'+branch or subprocess.check_output(['git','rev-parse','HEAD'],cwd=repo,text=True).strip()!=expected_parent:raise ValueError('documentation publication parent moved')
 if subprocess.check_output(['git','diff','--cached','--name-only','--']+relative,cwd=repo,text=True).strip():raise ValueError('owned documentation has externally staged changes')
 index=repo/('.restart_docs_index_'+uuid.uuid4().hex)
 env={**os.environ,'GIT_INDEX_FILE':str(index)}
 try:
  subprocess.run(['git','read-tree',expected_parent],cwd=repo,env=env,check=True,timeout=30)
  subprocess.run(['git','add','-f','--']+relative,cwd=repo,env=env,check=True,timeout=30)
  tree=subprocess.check_output(['git','write-tree'],cwd=repo,env=env,text=True,timeout=30).strip()
  changed=set(subprocess.check_output(['git','diff-tree','-r','--no-commit-id','--name-only',expected_parent,tree],cwd=repo,env=env,text=True,timeout=30).splitlines())
  if changed!=set(relative):raise ValueError('documentation commit changed-path census differs')
  commit=subprocess.check_output(['git','commit-tree',tree,'-p',expected_parent],input='Record accepted restart qualification and independent review\n',cwd=repo,env=env,text=True,timeout=30).strip()
  parent=subprocess.check_output(['git','rev-list','--parents','-n','1',commit],cwd=repo,text=True).split()
  if parent!=[commit,expected_parent]:raise ValueError('documentation commit parent differs')
  subprocess.run(['git','update-ref',head_ref,commit,expected_parent],cwd=repo,check=True,timeout=30)
  # Update ONLY our owned documentation entries in the user's real index.
  # Unrelated staged/working changes remain byte-for-byte untouched.
  subprocess.run(['git','reset','-q',commit,'--']+relative,cwd=repo,check=True,timeout=30)
  return commit
 finally:
  index.unlink(missing_ok=True)


def validate_review(raw):
 if type(raw)is not dict or raw.get('is_error') or type(raw.get('result'))is not str:raise ValueError('Claude did not return a successful structured review')
 review=json.loads(raw['result'])
 if type(review)is not dict or set(review)!={'schema','verdict','findings','reviewed_scope'} or review['schema']!='masy.accepted_restart.independent_review.v1':raise ValueError('unexpected independent review vocabulary')
 if review['verdict']!='accept' or review['findings']!=[] or review['reviewed_scope']!='exact submitted source-only candidate':raise ValueError('review did not accept the exact candidate without findings; Codex follow-up required')
 return review


def check_hashes(records):
 for path,digest in records.items():
  if sha(path)!=digest:raise ValueError('accepted control/source changed: '+path)



def verify_environment(reference,label):
 if sha(reference['path'])!=reference['sha256']:raise ValueError('qualified environment manifest changed')
 record=json.loads(Path(reference['path']).read_bytes())
 if sha(record['python_realpath'])!=record['python_sha256']:raise ValueError('qualified interpreter changed')
 query="import importlib.metadata as m,json; print(json.dumps({d.metadata.get('Name',''):d.version for d in m.distributions()},sort_keys=True))"
 observed=json.loads(subprocess.check_output([record['python_executable'],'-I','-B','-c',query],timeout=30))
 if observed!=record['packages']:raise ValueError('qualified package versions changed')
 for path,item in record['compiled_libraries'].items():
  no_cancel()
  if Path(path).stat().st_size!=item['bytes'] or sha(path)!=item['sha256']:raise ValueError('qualified compiled library changed: '+path)
 write(T/('environment_recheck_'+label+'_LOCAL_ONLY.json'),dict(utc=stamp(),passed=True,manifest_sha256=reference['sha256'],python_sha256=record['python_sha256'],packages=len(observed),compiled_libraries=len(record['compiled_libraries']),no_installations=True))


def no_cancel():
 if stopped():raise ValueError('automatic restart cancelled by user/controller')



def run_review_driver(command,wall_limit_s):
 """The source-only launcher owns/cleans up its separate-session Claude child."""
 start=time.monotonic();stop_time=None
 with (T/'automatic_review_driver.stdout').open('x') as out,(T/'automatic_review_driver.stderr').open('x') as err:
  child=subprocess.Popen(command,stdout=out,stderr=err,start_new_session=True)
  try:
   while child.poll() is None:
    if stopped() or time.monotonic()-start>wall_limit_s:
     if stop_time is None:
      os.killpg(child.pid,signal.SIGTERM);stop_time=time.monotonic()
     elif time.monotonic()-stop_time>30:
      # Only SOURCE-REVIEW processes are eligible for bounded force cleanup.
      path=T/'final_review_launch.json'
      if path.exists():
       rec=json.loads(path.read_bytes());pid=rec.get('pid')
       try:
        info=Path(f'/proc/{pid}/stat').read_text().rsplit(')',1)[1].split()
        if rec.get('source_only') is True and info[19]==str(rec.get('start_ticks')) and int(info[1])==child.pid and int(info[2])==pid:
         os.killpg(pid,signal.SIGTERM)
       except FileNotFoundError:pass
      # The launcher itself has a finally block and an independent finite bound;
      # keep it alive until it genuinely reaps its child, instead of orphaning it.
    try:child.wait(timeout=1)
    except subprocess.TimeoutExpired:pass
  finally:
   if child.poll() is None:os.killpg(child.pid,signal.SIGTERM)
   child.wait()
  code=child.wait()
 if code!=0 or stop_time is not None:raise ValueError('independent Claude review failed/cancelled/limited; no automatic retry')


def pause_guard(child,start_ticks):
 """Signal only the authenticated owned guard; its policy pauses/holds model."""
 if child.poll() is not None:return
 info=Path(f'/proc/{child.pid}/stat').read_text().rsplit(')',1)[1].split()
 if str(info[19])!=str(start_ticks) or int(info[1])!=os.getpid() or int(info[2])!=child.pid or os.stat(f'/proc/{child.pid}').st_uid!=os.getuid():raise ValueError('owned guard identity changed; no signal sent')
 os.killpg(child.pid,signal.SIGTERM)


def wait_guard(child,state,policy,start_ticks,already_paused=False):
 """Cancellation forwards to pause-and-hold and retains supervision/reaping."""
 paused=already_paused
 while child.poll() is None:
  try:
   if stopped() and not paused:
    pause_guard(child,start_ticks);paused=True
   state.update(utc=stamp(),model_launched=Path(policy['run_directory'],'launch.json').is_file())
   if paused:state['phase']='cancelled_guard_retained_holding_model'
   write(STATE,state)
  except Exception as exc:
   state['monitor_error']=f'{type(exc).__name__}: {exc}'
   if not paused:pause_guard(child,start_ticks);paused=True
  try:child.wait(timeout=1)
  except subprocess.TimeoutExpired:pass
 return child.wait()


def main(argv=None):
 signal.signal(signal.SIGTERM,signal_handler);signal.signal(signal.SIGINT,signal_handler)
 ap=argparse.ArgumentParser();ap.add_argument('--policy-sha256',required=True);args=ap.parse_args(argv)
 policy_path=T/'conditional_acceptance_policy.json'
 if sha(policy_path)!=args.policy_sha256:raise ValueError('conditional acceptance policy changed')
 policy=json.loads(policy_path.read_bytes())
 if policy['schema']!='masy.conditional_restart_acceptance.v1' or policy['codex_pre_authorized'] is not True:raise ValueError('Codex preauthorization required')
 reset=datetime.datetime.fromisoformat(policy['earliest_review_utc']).timestamp()
 deadline=reset+policy['ready_grace_s']
 identity=dict(pid=os.getpid(),start_ticks=Path('/proc/self/stat').read_text().rsplit(')',1)[1].split()[19])
 state=dict(schema='masy.automatic_restart_state.v1',utc_start=stamp(),identity=identity,phase='waiting_for_recorded_claude_reset',earliest_review_utc=policy['earliest_review_utc'],policy_sha256=args.policy_sha256,model_launched=False)
 write(STATE,state);print(json.dumps(state),flush=True)
 while time.time()<reset:
  no_cancel()
  if sha(policy_path)!=args.policy_sha256:raise ValueError('waiting policy changed')
  state.update(utc=stamp(),wait_remaining_s=round(reset-time.time()));write(STATE,state)
  time.sleep(min(10,max(0.01,reset-time.time())))
 no_cancel();check_hashes(policy['controls']);check_hashes(policy['submitted_sources'])
 if time.time()>deadline:raise ValueError('recorded review window expired; no later automatic retry')
 state.update(phase='independent_source_review',utc=stamp());write(STATE,state)
 command=['/home/okin/MAPLE/.venv/bin/python','-I','-B',str(T/'launch_claude.py'),'final_review','--review','--workspace','final_review_author','--limit',str(policy['claude_wall_limit_s'])]
 run_review_driver(command,policy['claude_wall_limit_s']+60)
 report=json.loads((T/'final_review_stdout.json').read_bytes());review=validate_review(report)
 no_cancel();check_hashes(policy['controls']);check_hashes(policy['submitted_sources'])
 if sha(policy_path)!=args.policy_sha256:raise ValueError('conditional policy changed during review')
 for item in policy['repositories']:
  head=subprocess.check_output(['git','rev-parse','HEAD'],cwd=item['path'],text=True).strip()
  branch=subprocess.check_output(['git','branch','--show-current'],cwd=item['path'],text=True).strip()
  if head!=item['expected_head'] or branch!=item['branch']:raise ValueError('publication baseline moved; no automatic rebind')
 verify_environment(policy['environment_manifest'],'post_review')
 for path,digest in policy['verification_receipts'].items():
  if sha(path)!=digest:raise ValueError('Codex verification receipt changed')
 acceptance=dict(schema='masy.conditional_restart_acceptance_receipt.v1',utc=stamp(),accepted=True,policy_sha256=args.policy_sha256,independent_review_sha256=sha(T/'final_review_stdout.json'),review=review,codex_basis='preauthorized exact candidate with independently executed CPU/GPU/original-wind2/fresh-process checks plus source-only independent review; no findings',scope='publish exact accepted branches and retry water_2 only from saved wind2; no other events or physical parameter changes')
 write(T/'conditional_acceptance_LOCAL_ONLY.json',acceptance)
 state.update(phase='accepted_publication',utc=stamp());write(STATE,state)
 for index,item in enumerate(policy['repositories']):
  no_cancel()
  publish_oid=item['expected_head']
  if subprocess.check_output(['git','rev-parse','HEAD'],cwd=item['path'],text=True).strip()!=publish_oid or subprocess.check_output(['git','branch','--show-current'],cwd=item['path'],text=True).strip()!=item['branch']:raise ValueError('publication baseline moved during prior push/review')
  if item.get('record_acceptance_docs'):
   check_hashes(policy['owned_docs'])
   note='\n\nAutomatic independent source review accepted the exact submitted candidate at '+acceptance['utc']+'. Codex conditional acceptance policy SHA256 '+args.policy_sha256+' was satisfied: prior independent CPU/GPU/original-wind2/fresh-process checks plus an independent Claude review with no findings. Final review receipt: final_review_stdout.json; source submission hashes: final_review_submitted.json. This acceptance covers source publication and final-water-only retry; it does not claim the subsequent storm has completed.\n'
   for doc in policy['owned_docs']:
    with Path(doc).open('a') as handle:handle.write(note)
   audit_path=T/'review_acceptance.json';write(audit_path,acceptance)
   paths=list(policy['owned_docs'])+[str(audit_path),str(T/'final_review_stdout.json'),str(T/'final_review_submitted.json'),str(T/'final_review_launch.json')]
   publish_oid=commit_owned_docs(item['path'],item['branch'],item['expected_head'],paths)
  with (T/f'automatic_push_{index}.stdout').open('x') as out,(T/f'automatic_push_{index}.stderr').open('x') as err:
   pushed=subprocess.run(['git','push','origin',publish_oid+':refs/heads/'+item['branch']],cwd=item['path'],stdout=out,stderr=err,timeout=120)
  if pushed.returncode!=0:raise ValueError('accepted source push failed; no model automatically launched')
 no_cancel()
 config=json.loads(Path(policy['guard_template']).read_bytes())
 config['expected_sha256'][str(T/'conditional_acceptance_LOCAL_ONLY.json')]=sha(T/'conditional_acceptance_LOCAL_ONLY.json')
 config['expected_sha256'][str(T/'final_review_stdout.json')]=sha(T/'final_review_stdout.json')
 config['command']+= [sha(T/'conditional_acceptance_LOCAL_ONLY.json'),args.policy_sha256]
 config_path=T/'final_water_guard_config_LOCAL_ONLY.json';write(config_path,config)
 no_cancel();check_hashes(policy['controls'])
 checkpoint=policy['restart_checkpoint']
 command=['/home/okin/MAPLE/.venv/bin/python','-I','-B',str(T/'controls/restart_supervisor.py'),'--supervisor',policy['supervisor']['path'],'--supervisor-sha256',policy['supervisor']['sha256'],'--restart-envelope',checkpoint['path'],'--restart-sha256',checkpoint['sha256'],'--config',str(config_path)]
 state.update(phase='starting_final_water_only',utc=stamp(),guard_config_sha256=sha(config_path));write(STATE,state)
 with (T/'automatic_guard.stdout').open('x') as out,(T/'automatic_guard.stderr').open('x') as err:
  child=None
  try:
   child=subprocess.Popen(command,stdout=out,stderr=err,start_new_session=True)
   state.update(phase='final_water_supervised',guard_pid=child.pid,guard_start_ticks=Path(f'/proc/{child.pid}/stat').read_text().rsplit(')',1)[1].split()[19],model_launched=False,utc=stamp())
   write(STATE,state)
   code=wait_guard(child,state,policy,state['guard_start_ticks'])
  finally:
   if child is not None and child.poll() is None:
    # A controller exception must retain the real guard and its model in RAM.
    pause_guard(child,state.get('guard_start_ticks'))
    code=wait_guard(child,state,policy,state.get('guard_start_ticks'),already_paused=True)
 state.update(phase='guard_closed',guard_exit_code=code,guard_reaped=True,utc=stamp(),model_launched=Path(policy['run_directory'],'launch.json').is_file());write(STATE,state)
 return 0 if code==0 else 2


if __name__=='__main__':
 try:raise SystemExit(main())
 except Exception as exc:
  prior=json.loads(STATE.read_bytes()) if STATE.exists() else {}
  prior.update(phase='stopped_requires_codex_followup',utc=stamp(),error=f'{type(exc).__name__}: {exc}',no_automatic_retry=True)
  write(STATE,prior);print(json.dumps(prior),flush=True);raise
