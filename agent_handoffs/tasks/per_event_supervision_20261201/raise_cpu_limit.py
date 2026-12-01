"""One administrator-only limit amendment; never signals or restarts the model."""
from pathlib import Path
import argparse
import datetime
import json
import os
import resource
import tempfile
import time

TASK = Path(__file__).resolve().parent
MODEL_PID = 1808960
START_TICKS = '96312035'
PARENT_PID = 1808957
OLD_LIMITS = (144000, 144010)
NEW_LIMITS = (576000, 576010)


def identity():
    raw = (Path('/proc') / str(MODEL_PID) / 'stat').read_text()
    fields = raw[raw.rfind(')') + 2:].split()
    if fields[19] != START_TICKS or int(fields[1]) != PARENT_PID or fields[0] == 'Z':
        raise RuntimeError('the exact owned active model identity no longer matches')
    if (Path('/proc') / str(MODEL_PID)).stat().st_uid != TASK.stat().st_uid:
        raise RuntimeError('model owner differs from the task owner')
    experiment = Path(json.loads((TASK / 'baseline.json').read_text())['experiment_root'])
    launch = json.loads((experiment / 'full_wind_01_LOCAL_ONLY/launch.json').read_text())
    if launch['pid'] != MODEL_PID or launch['start_ticks'] != START_TICKS:
        raise RuntimeError('owned launch record differs')
    argv = (Path('/proc') / str(MODEL_PID) / 'cmdline').read_bytes()
    if b'masy.paired_terrain_runner:main' not in argv:
        raise RuntimeError('owned model entry point differs')
    return fields[0]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    before_state = identity()
    before = resource.prlimit(MODEL_PID, resource.RLIMIT_CPU)
    if before not in (OLD_LIMITS, NEW_LIMITS):
        raise RuntimeError(f'unexpected CPU limit {before}; no change attempted')
    if not args.dry_run:
        if os.geteuid() != 0:
            raise PermissionError('administrator permission is required to raise this hard CPU limit')
        identity()
        if before != NEW_LIMITS:
            resource.prlimit(MODEL_PID, resource.RLIMIT_CPU, NEW_LIMITS)
    after_state = identity()
    after = resource.prlimit(MODEL_PID, resource.RLIMIT_CPU)
    if not args.dry_run and after != NEW_LIMITS:
        raise RuntimeError('kernel did not report the requested limits')
    receipt = dict(
        utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        pid=MODEL_PID, start_ticks=START_TICKS, parent_pid=PARENT_PID,
        before_cpu_soft_hard_s=list(before), requested_cpu_soft_hard_s=list(NEW_LIMITS),
        after_cpu_soft_hard_s=list(after), dry_run=args.dry_run,
        changed=before != after,
        model_state_before=before_state, model_state_after=after_state,
        model_restarted=False, model_signalled=False,
        reason='finite CPU ceiling for four separately supervised forty-hour events',
    )
    if not args.dry_run:
        # Keep every invocation, including idempotent repeats, as its own receipt.
        target = TASK / f'cpu_limit_amendment_{time.time_ns()}.json'
        receipt['receipt_path'] = str(target)
        fd, name = tempfile.mkstemp(prefix='.cpu_limit_', dir=TASK)
        temporary = Path(name)
        try:
            with os.fdopen(fd, 'w') as stream:
                os.fchmod(stream.fileno(), 0o644)
                stream.write(json.dumps(receipt, indent=2) + '\n')
                stream.flush()
                os.fsync(stream.fileno())
            os.link(temporary, target)  # exclusive publication; never replace history
        finally:
            temporary.unlink()
    print(json.dumps(receipt, indent=2))


if __name__ == '__main__':
    main()
