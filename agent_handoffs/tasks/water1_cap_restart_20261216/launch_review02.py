"""Bounded source-only independent review; owns and reaps its Claude child."""
from pathlib import Path
import datetime
import hashlib
import json
import subprocess
import time
import uuid

T = Path(__file__).resolve().parent
P = T / 'review02_source'
session = str(uuid.uuid4())
prompt = (P / 'prompt.md').read_text()
command = ['claude', '--effort', 'medium', '--print', '--restricted',
    '--permission-mode', 'dontAsk', '--permission-prompts', 'none',
    '--output-format', 'json', '--session-id', session,
    '--tools', 'Read,Glob,Grep', '--allowedTools', 'Read,Glob,Grep',
    '--strict-mcp-config', '--mcp-config', str(P / 'empty_mcp.json'),
    '--max-budget-usd', '12', '--append-system-prompt',
    'Independent bounded source-only review. Read only the supplied packet directory. '
    'No shell, execution, edits, agents, network tools or outside files. '
    'Saved model arrays, datasets and actual run logs are not authorized.', '--', prompt]
record = dict(command=command, cwd=str(P), session_id=session,
    prompt_sha256=hashlib.sha256(prompt.encode()).hexdigest(),
    submitted_files=[dict(path=str(p.relative_to(P)), bytes=p.stat().st_size,
                         sha256=hashlib.sha256(p.read_bytes()).hexdigest())
                     for p in sorted(P.rglob('*')) if p.is_file()],
    source_only=True, allowed_tools=['Read','Glob','Grep'], wall_limit_s=600,
    utc_start=datetime.datetime.now(datetime.timezone.utc).isoformat())
started = time.monotonic()
with (T/'review02_stdout.json').open('xb') as out, (T/'review02_stderr.log').open('xb') as err:
    child = subprocess.Popen(command, cwd=P, stdin=subprocess.DEVNULL, stdout=out, stderr=err)
    record.update(pid=child.pid, start_ticks=Path(f'/proc/{child.pid}/stat').read_text().rsplit(')',1)[1].split()[19], reaped=False)
    (T/'review02_launch.json').write_text(json.dumps(record,indent=2)+'\n')
    print(json.dumps(dict(pid=child.pid,session_id=session)),flush=True)
    timed_out = False
    try:
        code = child.wait(timeout=600)
    except subprocess.TimeoutExpired:
        timed_out = True
        child.terminate()
        try:
            code = child.wait(timeout=10)
        except subprocess.TimeoutExpired:
            child.kill()
            code = child.wait()
record.update(exit_code=code,reaped=True,timed_out=timed_out,wall_s=time.monotonic()-started,
    utc_end=datetime.datetime.now(datetime.timezone.utc).isoformat(),
    stdout_sha256=hashlib.sha256((T/'review02_stdout.json').read_bytes()).hexdigest(),
    stderr_sha256=hashlib.sha256((T/'review02_stderr.log').read_bytes()).hexdigest())
(T/'review02_launch.json').write_text(json.dumps(record,indent=2)+'\n')
print(json.dumps(dict(exit_code=code,reaped=True,wall_s=record['wall_s'])),flush=True)
