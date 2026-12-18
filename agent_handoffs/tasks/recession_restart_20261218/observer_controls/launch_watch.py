"""Launch only the reviewed read-only watch after Root binds actual owner births.

This never launches, resumes, signals or restarts a model or guard. The watcher
uses the existing bounded notification queue and is not a completion authority.
"""
from pathlib import Path
import argparse
import datetime
import hashlib
import json
import math
import os
import stat
import subprocess
import sys
import types

CONTROL = Path(__file__).resolve().parent
TASK = CONTROL.parent
CONFIG = CONTROL / 'watch_config_LOCAL_ONLY.json'


def read_bytes(path, limit=8 << 20):
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, 'rb') as handle:
        before = os.fstat(handle.fileno())
        if not stat.S_ISREG(before.st_mode) or before.st_size > limit:
            raise ValueError('bounded regular watch launch metadata required')
        raw = handle.read(limit + 1)
        after = os.fstat(handle.fileno())
    stamp = lambda x: (x.st_dev, x.st_ino, x.st_size, x.st_mtime_ns, x.st_ctime_ns)
    if stamp(before) != stamp(after) or len(raw) != before.st_size or len(raw) > limit:
        raise ValueError('watch launch metadata changed during read')
    return raw


def strict_json(raw):
    def reject(value):
        raise ValueError('nonfinite watch launch metadata: ' + value)
    def finite(value):
        parsed = float(value)
        if not math.isfinite(parsed):
            reject(value)
        return parsed
    return json.loads(raw, parse_constant=reject, parse_float=finite)


def load_adapter(config):
    """Guard-config SHA and exact source pins precede executing watch source."""
    guard_raw = read_bytes(TASK / 'guard_config_LOCAL_ONLY.json')
    if hashlib.sha256(guard_raw).hexdigest() != config['guard_config_sha256']:
        raise ValueError('bound guard configuration changed')
    pins = strict_json(guard_raw)['expected_sha256']
    source = CONTROL / 'watch.py'
    raw = read_bytes(source, 64 << 10)
    if (hashlib.sha256(raw).hexdigest() != pins.get(str(source))
            or hashlib.sha256(read_bytes(Path(__file__).resolve(), 64 << 10)).hexdigest()
                != pins.get(str(Path(__file__).resolve()))):
        raise ValueError('reviewed watch launcher or observer source changed')
    module = types.ModuleType('transport_balance_readonly_launch_adapter')
    module.__file__ = str(source)
    sys.modules[module.__name__] = module
    exec(compile(raw, str(source), 'exec'), module.__dict__)
    module.validate_config(config)
    return module


def birth(pid):
    fields = Path(f'/proc/{pid}/stat').read_text().rsplit(')', 1)[1].split()
    return dict(pid=pid, start_ticks=fields[19]), int(fields[1]), fields[0]


def require_live_pair(adapter, config):
    guard, _, guard_state = birth(config['guard']['pid'])
    model, ppid, model_state = birth(config['model']['pid'])
    if (guard != config['guard'] or model != config['model'] or ppid != guard['pid']
            or guard_state in ('Z', 'X') or model_state in ('Z', 'X')):
        raise ValueError('exact live guard/model births and genuine Popen parent required')
    state = adapter.v.read_json(config['guard_state'], optional=False)
    if not adapter.v.guard_matches(state, config) or not adapter.v.policy_matches(state, config):
        raise ValueError('actual guard state differs from bound identities or unchanged policy')
    return guard, model


def main(argv=None):
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument('--config', required=True)
    parser.add_argument('--config-sha256', required=True)
    args = parser.parse_args(argv)
    path = Path(args.config)
    if path != CONFIG or path.resolve() != path:
        raise ValueError('canonical task-only watch configuration required')
    raw = read_bytes(path)
    if hashlib.sha256(raw).hexdigest() != args.config_sha256:
        raise ValueError('watch configuration differs from external SHA256')
    config = strict_json(raw)
    adapter = load_adapter(config)
    guard, model = require_live_pair(adapter, config)
    command = ['/home/okin/MAPLE/.venv/bin/python', '-I', '-B', str(CONTROL / 'watch.py'),
               '--config', str(path), '--config-sha256', args.config_sha256]
    record = dict(command=command, guard=guard, model=model,
        config_sha256=args.config_sha256,
        utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        model_actions=0, callbacks_request_independent_verification=True,
        queue_is_not_delivery=True, physical_completion_claimed=False)
    with (CONTROL / 'watch_launch_claim_LOCAL_ONLY.json').open('x') as stream:
        json.dump(record, stream, indent=2, allow_nan=False)
    with (CONTROL / 'watch_stdout_LOCAL_ONLY.log').open('x') as stdout, (CONTROL / 'watch_stderr_LOCAL_ONLY.log').open('x') as stderr:
        child = subprocess.Popen(command, cwd=TASK, env=os.environ.copy(), stdin=subprocess.DEVNULL,
            stdout=stdout, stderr=stderr, start_new_session=True)
    identity, _, _ = birth(child.pid)
    record.update(watcher=identity, status='dispatched', watcher_reaping_not_yet_observed=True)
    with (CONTROL / 'watch_launch_LOCAL_ONLY.json').open('x') as stream:
        json.dump(record, stream, indent=2, allow_nan=False)
        stream.write('\n')
    print(json.dumps(record, allow_nan=False), flush=True)


if __name__ == '__main__':
    main()
