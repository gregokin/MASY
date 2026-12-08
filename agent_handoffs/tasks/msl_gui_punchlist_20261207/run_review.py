from pathlib import Path
import datetime, json, os, signal, subprocess, sys, time, uuid

task=Path(__file__).resolve().parent
packet=task/'reviews'/sys.argv[1]
session=str(uuid.uuid4())
subprocess.run(['claude','--help'],stdout=(packet/'claude_help.txt').open('w'),check=True)
args=['claude','--print','--permission-mode','auto','--restricted','--tools','Read,Glob,Grep','--allowedTools','Read,Glob,Grep','--strict-mcp-config','--mcp-config','{"mcpServers":{}}','--disable-slash-commands','--output-format','stream-json','--verbose','--session-id',session]
prompt='Read '+str(packet/'review_prompt.md')+' and perform that independent source-only review. You may only Read/Glob/Grep supplied source packet files. Return your findings and verdict in this turn; no agents/tools except Read/Glob/Grep. User authorizes the source-only auto review.'
with (packet/'stdout.jsonl').open('wb') as out,(packet/'stderr.txt').open('wb') as err:
    p=subprocess.Popen(args,cwd=packet,stdin=subprocess.PIPE,stdout=out,stderr=err,start_new_session=True)
    birth=Path(f'/proc/{p.pid}/stat').read_text().split()[21]
    (packet/'launch.json').write_text(json.dumps({'command':args,'session_id':session,'pid':p.pid,'start_identity':birth,'started_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'wall_limit_s':900},indent=2)+'\n')
    p.stdin.write(prompt.encode());p.stdin.close();start=time.monotonic();timeout=False
    try:
        while p.poll() is None:
            if time.monotonic()-start>900:
                timeout=True;os.killpg(p.pid,signal.SIGTERM);break
            time.sleep(.3)
    finally:
        if p.poll() is None:
            try:p.wait(timeout=10)
            except subprocess.TimeoutExpired:os.killpg(p.pid,signal.SIGKILL)
        code=p.wait()
        receipt=dict(session_id=session,pid=p.pid,start_identity=birth,exit_code=code,reaped=True,timed_out=timeout,elapsed_s=time.monotonic()-start,ended_utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
        (packet/'exit.json').write_text(json.dumps(receipt,indent=2)+'\n')
        for line in (packet/'stdout.jsonl').read_text().splitlines():
            try:
                r=json.loads(line)
                if r.get('type')=='result':(packet/'result.txt').write_text(r.get('result',''))
            except ValueError:pass
        print(json.dumps(receipt),flush=True)
