"""Local process lifecycle fixtures only: never invoke Claude or any model."""
from pathlib import Path
import importlib.util,json,os,signal,subprocess,sys,threading,time
import pytest
T=Path(__file__).resolve().parent

def load(name,path):
 spec=importlib.util.spec_from_file_location(name,path);mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod);return mod


@pytest.mark.parametrize('cancel',[False,True])
def test_source_review_launcher_reaps_owned_child_on_limit_or_cancel(tmp_path,monkeypatch,cancel):
 launcher=load('source_launcher_fixture',T/'launch_claude.py')
 monkeypatch.setattr(launcher,'__file__',str(tmp_path/'launch_claude.py'))
 (tmp_path/'fixture_author').mkdir();(tmp_path/'fixture_author/a.py').write_text('pass\n')
 (tmp_path/'fixture_prompt_01.md').write_text('local lifecycle fixture; no actual Claude invocation')
 real_popen=subprocess.Popen
 monkeypatch.setattr(launcher.subprocess,'run',lambda *a,**kw:subprocess.CompletedProcess(a[0],0))
 children=[]
 def spawn(command,**kw):
  child=real_popen([sys.executable,'-I','-B','-c','import time; time.sleep(30)'],**kw);children.append(child);return child
 monkeypatch.setattr(launcher.subprocess,'Popen',spawn)
 previous={sig:signal.getsignal(sig) for sig in (signal.SIGTERM,signal.SIGINT)}
 timer=threading.Timer(0.2,lambda:os.kill(os.getpid(),signal.SIGTERM)) if cancel else None
 if timer:timer.start()
 try:code=launcher.main(['fixture','--review','--workspace','fixture_author','--limit','5' if cancel else '1'])
 finally:
  if timer:timer.join()
  for sig,handler in previous.items():signal.signal(sig,handler)
 assert code==2 and children[0].poll() is not None and not Path('/proc',str(children[0].pid)).exists()
 rec=json.loads((tmp_path/'fixture_launch.json').read_bytes())
 assert rec['reaped'] is True and rec['termination_reason']==('source_review_cancelled' if cancel else 'wall_limit')


def test_guard_cancel_forwards_pause_and_keeps_waiting_until_owned_guard_exits(tmp_path,monkeypatch):
 mod=load('conditional_guard_fixture',T/'conditional_review_and_run.py')
 monkeypatch.setattr(mod,'STATE',tmp_path/'state.json');monkeypatch.setattr(mod,'CANCEL',tmp_path/'cancel')
 ready=tmp_path/'ready';paused=tmp_path/'paused';release=tmp_path/'release'
 code="import signal,time,pathlib,sys; p=pathlib.Path(sys.argv[1]); signal.signal(signal.SIGTERM,lambda *a:(p/'paused').write_text('held')); (p/'ready').write_text('ready');\nwhile not (p/'release').exists():time.sleep(.01)"
 child=subprocess.Popen([sys.executable,'-I','-B','-c',code,str(tmp_path)],start_new_session=True)
 deadline=time.monotonic()+10
 while not ready.exists() and time.monotonic()<deadline:time.sleep(.01)
 assert ready.exists()
 start=Path('/proc',str(child.pid),'stat').read_text().rsplit(')',1)[1].split()[19]
 (tmp_path/'cancel').touch();observed=[]
 def let_guard_exit_after_hold():
  while not paused.exists() and time.monotonic()<deadline:time.sleep(.01)
  observed.append(paused.exists() and child.poll() is None)
  time.sleep(.1);release.touch()
 thread=threading.Thread(target=let_guard_exit_after_hold);thread.start()
 try:status=mod.wait_guard(child,{},dict(run_directory=str(tmp_path/'model_run')),start)
 finally:
  release.touch();thread.join();child.wait(timeout=10)
 assert status==0 and observed==[True] and child.returncode==0
 assert json.loads((tmp_path/'state.json').read_bytes())['phase']=='cancelled_guard_retained_holding_model'
