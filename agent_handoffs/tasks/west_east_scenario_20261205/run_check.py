"""Run one finite check, retaining separate logs and exact source manifests."""
from pathlib import Path
import datetime
import hashlib
import json
import os
import signal
import subprocess
import sys
import time

base = Path(__file__).resolve().parent
role = sys.argv[1]
spec = json.loads((base / (role + '_command.json')).read_text())


def sources():
    result = {}
    for name, root in spec.get('watch_sources', {}).items():
        root = Path(root)
        result[name] = {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(root.rglob('*')) if p.is_file() and '__pycache__' not in p.parts
            and p.suffix not in ('.pyc', '.pyo')}
    return result


before = sources()
started = time.monotonic()
record = dict(spec=spec, sources_before=before,
    utc_start=datetime.datetime.now(datetime.timezone.utc).isoformat())
with (base / (role + '_stdout_LOCAL_ONLY.log')).open('x') as out, (base / (role + '_stderr_LOCAL_ONLY.log')).open('x') as err:
    child = subprocess.Popen(spec['argv'], cwd=spec['cwd'],
        env={**os.environ, **spec.get('env', {})}, stdout=out, stderr=err, start_new_session=True)
    record.update(pid=child.pid, start_ticks=Path(f'/proc/{child.pid}/stat').read_text().rsplit(')', 1)[1].split()[19])
    (base / (role + '_running.json')).write_text(json.dumps(record, indent=2)+'\n')
    print(json.dumps(dict(role=role, pid=child.pid, start_ticks=record['start_ticks'])), flush=True)
    try:
        code = child.wait(timeout=spec.get('timeout_s', 300))
        timed_out = False
    except subprocess.TimeoutExpired:
        timed_out = True
        os.killpg(child.pid, signal.SIGTERM)
        try:
            code = child.wait(timeout=5)
        except subprocess.TimeoutExpired:
            os.killpg(child.pid, signal.SIGKILL)
            code = child.wait()
after = sources()
record.update(exit_code=code, timed_out=timed_out, wall_s=time.monotonic()-started,
    sources_after=after, source_stable=before==after, reaped=True,
    utc_end=datetime.datetime.now(datetime.timezone.utc).isoformat())
(base / (role + '_receipt.json')).write_text(json.dumps(record, indent=2)+'\n')
print(json.dumps({k:record[k] for k in ('exit_code','timed_out','wall_s','source_stable','reaped')}), flush=True)
raise SystemExit(code if code else (0 if before==after else 97))
