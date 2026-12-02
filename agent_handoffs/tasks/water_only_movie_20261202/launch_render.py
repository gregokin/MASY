"""Own only the new CPU movie-render process; never signal a native model."""
from pathlib import Path
import datetime
import argparse
import json
import os
import resource
import subprocess
import time

task = Path(__file__).resolve().parent
parser = argparse.ArgumentParser()
parser.add_argument('--attempt', choices=('01', '02'), default='01')
attempt = parser.parse_args().attempt
selected = json.loads((task / f'render_command_{attempt}.json').read_text())
command = selected['command']
environment = dict(os.environ, CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1',
                   MPLBACKEND='Agg', MPLCONFIGDIR=str(task / 'matplotlib_cache_LOCAL_ONLY'))


def limits():
    resource.setrlimit(resource.RLIMIT_CPU, (600, 610))
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    resource.setrlimit(resource.RLIMIT_FSIZE, (2 << 30, 2 << 30))
    resource.setrlimit(resource.RLIMIT_NOFILE, (2048, 2048))


started = time.monotonic()
with (task / f'render_{attempt}.stdout.log').open('xb') as out, (task / f'render_{attempt}.stderr.log').open('xb') as err:
    child = subprocess.Popen(command, cwd=task.parents[2], env=environment, stdin=subprocess.DEVNULL,
                             stdout=out, stderr=err, start_new_session=True, preexec_fn=limits)
    ticks = Path(f'/proc/{child.pid}/stat').read_text().rsplit(')', 1)[1].split()[19]
    record = dict(command=command, pid=child.pid, start_ticks=ticks,
                  utc_start=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                  cpu_only=True, wall_limit_s=900, cpu_limit_s=600, ffmpeg_threads=1)
    (task / f'render_launch_{attempt}.json').write_text(json.dumps(record, indent=2) + '\n')
    while child.poll() is None:
        try:
            child.wait(timeout=1)
        except subprocess.TimeoutExpired:
            pass
    code = child.wait()
record.update(exit_code=code, reaped=True, wall_s=time.monotonic() - started,
              utc_end=datetime.datetime.now(datetime.timezone.utc).isoformat())
(task / f'render_exit_{attempt}.json').write_text(json.dumps(record, indent=2) + '\n')
print(json.dumps(dict(exit_code=code, reaped=True, wall_s=record['wall_s'])), flush=True)
raise SystemExit(code)
