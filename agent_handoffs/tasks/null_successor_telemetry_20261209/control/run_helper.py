"""One bounded owned setup helper; production is deliberately not a mode."""
from pathlib import Path
import argparse
import datetime
import hashlib
import json
import os
import resource
import signal
import subprocess
import sys
import time
import predecessor as pred

TASK = Path(__file__).resolve().parent.parent


def main(argv=None):
    p = argparse.ArgumentParser(allow_abbrev=False)
    p.add_argument('--mode', choices=('inputs', 'checkpoint', 'validate'), required=True)
    p.add_argument('--checkpoint-only-sha256')
    a = p.parse_args(argv)
    pred.require((a.checkpoint_only_sha256 is not None) == (a.mode == 'validate'), 'validation hash/mode mismatch')
    pins = pred.document(TASK / 'accepted_source_manifest.json')
    for path, digest in pins['files'].items():
        pred.require(pred.sha(path) == digest, 'accepted helper source changed: ' + path)
    pred.verify()
    if a.mode == 'checkpoint':
        vendor = pred.pinned(pred.ROOT / 'per_event_supervision_20261201/controls/supervisor.py',
            'aeed998fc663970adae5629cc4c4a684fef9042998bd523e998307cbd23903fa', 'null_checkpoint_vendor')
        gpu = vendor.nvidia_smi_probe(pred.UUID)
        pred.require(gpu.memory_used_mib < vendor.GPU_IDLE_MAX_MIB and gpu.utilization_pct == 0,
                     'GPU1 is occupied; no setup helper launched')
    limit = 900 if a.mode == 'checkpoint' else 300
    command = ['/home/okin/MAPLE/.venv/bin/python', '-B', str(TASK/'control/case_adapter.py'),
        '--mode', a.mode, '--spec', str(pred.ROOT/'tripled_rain_pair_20261207/null_1080/spec_LOCAL_ONLY.json'),
        '--spec-sha256', '7b42f225dc58594daeb534a588a23357da0e11e7f2860756b28953a621743367']
    if a.mode == 'checkpoint':
        command += ['--checkpoint-only']
    if a.mode == 'validate':
        command += ['--checkpoint-only-sha256', a.checkpoint_only_sha256]
    def limits():
        resource.setrlimit(resource.RLIMIT_CPU, (limit, limit+5))
        resource.setrlimit(resource.RLIMIT_FSIZE, (2 << 30, 2 << 30))
        resource.setrlimit(resource.RLIMIT_NOFILE, (2048, 2048))
        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    record = dict(command=command, mode=a.mode, wall_limit_s=limit, physical_uuid=pred.UUID,
        utc_start=datetime.datetime.now(datetime.timezone.utc).isoformat(), no_transport=True)
    child = None
    reason = None
    stopped = []
    for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, lambda number, frame: stopped.append(number))
    start = time.monotonic()
    try:
        with (TASK/(a.mode+'_stdout_LOCAL_ONLY.log')).open('xb') as out, \
             (TASK/(a.mode+'_stderr_LOCAL_ONLY.log')).open('xb') as err:
            child = subprocess.Popen(command, cwd=TASK, stdout=out, stderr=err, start_new_session=True,
                preexec_fn=limits, env=dict(PATH='/home/okin/MAPLE/.venv/bin:/usr/bin:/bin',
                    LC_ALL='C.UTF-8', PYTHONDONTWRITEBYTECODE='1', CUDA_VISIBLE_DEVICES=pred.UUID,
                    OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1'))
            record.update(pid=child.pid, start_ticks=Path('/proc',str(child.pid),'stat').read_text().rsplit(')',1)[1].split()[19])
            (TASK/(a.mode+'_launch_LOCAL_ONLY.json')).write_text(json.dumps(record,indent=2)+'\n')
            while child.poll() is None:
                if stopped:
                    reason = 'owned_setup_helper_cancelled'
                    break
                if time.monotonic()-start > limit:
                    reason = 'helper_wall_limit'
                    break
                if max((TASK/(a.mode+'_'+n+'_LOCAL_ONLY.log')).stat().st_size for n in ('stdout','stderr')) > 4 << 20:
                    reason = 'helper_log_limit'
                    break
                try:
                    rss = next(x for x in Path('/proc',str(child.pid),'status').read_text().splitlines() if x.startswith('VmRSS:'))
                    if int(rss.split()[1]) * 1024 > 6 << 30:
                        reason = 'helper_rss_limit'
                        break
                except (FileNotFoundError, StopIteration):
                    pass
                try:
                    child.wait(timeout=1)
                except subprocess.TimeoutExpired:
                    pass
    except BaseException:
        reason = reason or 'helper_launcher_exception'
        raise
    finally:
        if child is not None:
            if child.poll() is None:
                os.killpg(child.pid, signal.SIGTERM)
                try:
                    child.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    os.killpg(child.pid, signal.SIGKILL)
            code = child.wait()
            record.update(exit_code=code, reaped=True, termination_reason=reason,
                wall_s=time.monotonic()-start, utc_end=datetime.datetime.now(datetime.timezone.utc).isoformat())
            (TASK/(a.mode+'_exit_LOCAL_ONLY.json')).write_text(json.dumps(record,indent=2)+'\n')
    print(json.dumps(record), flush=True)
    return code if not reason else 2


if __name__ == '__main__':
    raise SystemExit(main())
