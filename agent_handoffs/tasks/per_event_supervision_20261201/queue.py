"""Serial continuation under the independently supervised per-event policy.

This coordinator never signals a model. A native run remains owned by its
memory-preserving guard, including when this coordinator is interrupted.
"""
from pathlib import Path
import argparse
import datetime
import fcntl
import hashlib
import json
import os
import signal
import subprocess
import tempfile
import time


def read_json(path):
    path = Path(path)
    if path.stat().st_size > 8 << 20:
        raise RuntimeError('metadata exceeds bound: ' + str(path))
    return json.loads(path.read_text())


def identity(pid):
    try:
        fields = Path(f'/proc/{pid}/stat').read_text().rsplit(')', 1)[1].split()
    except (FileNotFoundError, ProcessLookupError):
        return None
    return {'start_ticks': fields[19], 'state': fields[0], 'ppid': int(fields[1])}


def write_json(path, record):
    path = Path(path)
    fd, name = tempfile.mkstemp(prefix='.' + path.name + '.', dir=path.parent)
    temporary = Path(name)
    try:
        with os.fdopen(fd, 'w') as stream:
            stream.write(json.dumps(record, indent=2) + '\n')
            stream.flush()
            os.fsync(stream.fileno())
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def validate_identity(pid, ticks):
    if type(pid) is not int or pid <= 1 or type(ticks) is not str or not ticks.isdecimal():
        raise RuntimeError('PID/start identity must be an integer PID and decimal string ticks')


class Queue:
    def __init__(self, config):
        self.c = config
        self.stop_signal = None
        self.child = None
        self.child_start = None
        self.child_label = None
        self.started = datetime.datetime.now(datetime.timezone.utc).isoformat()
        self.self_identity = identity(os.getpid())
        validate_identity(config['old_queue_pid'], config['old_queue_start_ticks'])
        if config['event_ids'] != ['wind_1', 'water_1', 'wind_2', 'water_2']:
            raise RuntimeError('the exact four-event sequence is required')

    def publish(self, stage, **extra):
        record = dict(
            stage=stage, complete=False, outputs_ready=False, pid=os.getpid(),
            start_ticks=self.self_identity['start_ticks'], utc_start=self.started,
            utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
            wind_run=self.c['wind_run'], null_run=self.c['null_run'],
            selected_gpu=self.c['gpu_uuid'], policy='forty_hours_per_scheduled_event')
        record.update(extra)
        write_json(self.c['state_path'], record)

    def check(self):
        if self.stop_signal is not None:
            raise RuntimeError('queue_' + signal.Signals(self.stop_signal).name)
        for name, sha in self.c['source_sha256'].items():
            path = Path(name)
            if not path.is_absolute() or path.stat().st_size > 16 << 20:
                raise RuntimeError('source/control path or size outside bound')
            if hashlib.sha256(path.read_bytes()).hexdigest() != sha:
                raise RuntimeError('queue source/control changed: ' + name)

    def best_effort_publish(self, stage, **extra):
        try:
            self.publish(stage, **extra)
        except OSError:
            # Metadata I/O cannot bypass retaining/reaping an owned guard.
            pass

    def gpu_idle(self):
        uuid = self.c['gpu_uuid']
        probe = subprocess.Popen(['/usr/lib/wsl/lib/nvidia-smi', '--query-gpu=uuid,memory.used,utilization.gpu',
                                '--format=csv,noheader,nounits', '--id=' + uuid],
                               stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        try:
            out, _ = probe.communicate(timeout=10)
        except subprocess.TimeoutExpired:
            try:
                probe.kill()  # only this telemetry helper; no model exists at this B gate
            except ProcessLookupError:
                pass
            try:
                probe.communicate(timeout=2)
            except subprocess.TimeoutExpired:
                pass
            raise RuntimeError('GPU idle query timed out; B not launched') from None
        row = out.strip().split(',')
        if (probe.returncode != 0 or len(row) != 3 or row[0].strip() != uuid
                or int(row[1]) >= 64 or int(row[2]) != 0):
            raise RuntimeError('selected GPU is not freshly idle; B not launched')
        self.publish('null_launch_device_gate_passed', physical_uuid=uuid,
                     observed_memory_mib=int(row[1]), observed_utilization_pct=int(row[2]))

    def complete(self, run_path, effective_exit, expected_guard=None):
        """Join effective guard acceptance with genuine native completion."""
        receipt = read_json(effective_exit)
        # These receipt keys are the reviewed supervisor contract; no legacy
        # termination reason is rewritten or silently substituted.
        if not (receipt['success'] is True and receipt['reaping']['verified'] is True
                and type(receipt['model_exit_code']) is int and receipt['model_exit_code'] == 0):
            raise RuntimeError('effective supervisor did not accept completion')
        if (receipt['policy']['event_wall_s'] != 144000
                or receipt['policy']['event_ids'] != self.c['event_ids']
                or receipt['gpu_uuid'] != self.c['gpu_uuid']
                or receipt.get('sources_unchanged_at_exit') is not True
                or receipt.get('ownership_assumed') is not True):
            raise RuntimeError('effective policy/source/device acceptance differs')
        if (receipt.get('schema') != 'masy.per_event_supervision.exit.v1'
                or receipt['policy'].get('fixture') is not False):
            raise RuntimeError('only the production supervision receipt is accepted')
        guard = receipt['supervisor']
        validate_identity(guard['pid'], guard['start_ticks'])
        if expected_guard is not None and (guard['pid'], guard['start_ticks']) != expected_guard:
            raise RuntimeError('completion was not emitted by the queue-owned guard')
        launch = read_json(Path(run_path) / 'launch.json')
        validate_identity(launch['pid'], launch['start_ticks'])
        model = receipt['model']
        validate_identity(model['pid'], model['start_ticks'])
        if (model['pid'] != launch['pid'] or model['start_ticks'] != launch['start_ticks']):
            raise RuntimeError('effective completion identity differs from launch')
        current = identity(launch['pid'])
        if current is not None and current['start_ticks'] == launch['start_ticks']:
            raise RuntimeError('completed model is not yet genuinely reaped/gone')
        result = read_json(Path(run_path) / 'model/result.json')
        if not all(result[k] is True for k in
                   ('complete', 'physical_complete', 'movie_history_complete')):
            raise RuntimeError('native physical/history result is incomplete')
        if [e['event_id'] for e in result['accepted_events']] != self.c['event_ids']:
            raise RuntimeError('native accepted event sequence differs')
        return receipt

    def wait_effective(self, run_path, effective_exit, label):
        self.publish('waiting_for_' + label)
        while True:
            self.check()
            try:
                read_json(effective_exit)
                break
            except (FileNotFoundError, json.JSONDecodeError):
                pass
            time.sleep(1)
        return self.complete(run_path, effective_exit, tuple(self.c['wind_guard_identity']))

    def run_child(self, command, label, wall_limit=None, environment=None):
        self.check()
        start = time.monotonic()
        self.child_label = label
        with Path(self.c['log_root'] + '/' + label + '.stdout').open('xb') as out, \
                Path(self.c['log_root'] + '/' + label + '.stderr').open('xb') as err:
            self.child = subprocess.Popen(command, cwd=self.c['work_root'], env=environment,
                                          stdin=subprocess.DEVNULL,
                                          stdout=out, stderr=err, start_new_session=True)
            self.child_start = identity(self.child.pid)['start_ticks']
            while self.child.poll() is None:
                self.check()
                if wall_limit is not None and time.monotonic() - start > wall_limit:
                    raise RuntimeError(label + ' exceeded finite analysis allowance')
                try:
                    self.child.wait(timeout=1)
                except subprocess.TimeoutExpired:
                    pass
            code = self.child.wait()
            completed_identity = (self.child.pid, self.child_start)
            self.child = None
            self.child_start = None
            self.child_label = None
            if code != 0:
                raise RuntimeError(label + ' exited ' + str(code))
            return completed_identity

    def preserve_owned_child(self):
        if self.child is None or self.child.poll() is not None:
            if self.child is not None:
                self.child.wait()
            return
        now = identity(self.child.pid)
        if now is None:
            self.child.wait()
            return
        if self.child_start is not None and now['start_ticks'] != self.child_start:
            raise RuntimeError('owned child identity lost; no signal sent')
        if self.child_label == 'null_guard':
            # The guard handles TERM by stopping its own model in memory and
            # remaining its holder. Never kill this guard or its native child.
            signalled = False
            while self.child.poll() is None:
                # A new guard's default signal disposition can kill it before
                # its handlers exist. Wait for its authenticated ready state.
                try:
                    ready = read_json(self.c['null_guard_state'])
                    guard_identity = ready.get('supervisor', {}) if type(ready) is dict else {}
                    if type(guard_identity) is not dict:
                        guard_identity = {}
                    ready_identity = (guard_identity.get('pid'), guard_identity.get('start_ticks'))
                    if ready_identity == (self.child.pid, self.child_start) and not signalled:
                        os.kill(self.child.pid, signal.SIGTERM)
                        signalled = True
                except Exception:
                    # Missing/malformed/unreadable readiness cannot abandon the
                    # owned guard or permit a signal before its handler exists.
                    pass
                self.best_effort_publish('holding_null_guard', guard_pid=self.child.pid,
                                         guard_start_ticks=self.child_start,
                                         hold_requested=signalled)
                time.sleep(1)
            code = self.child.wait()
            self.best_effort_publish('incomplete_guard_exited', guard_pid=self.child.pid,
                                     guard_exit_code=code)
        elif self.child_label in ('comparison', 'movies'):
            # These are bounded post-completion analysis processes only.
            try:
                os.killpg(self.child.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            try:
                self.child.wait(timeout=5)
            except subprocess.TimeoutExpired:
                now = identity(self.child.pid)
                if now is not None and now['start_ticks'] == self.child_start:
                    try:
                        os.killpg(self.child.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                self.child.wait()
        else:
            self.best_effort_publish('holding_unknown_owned_child', child_pid=self.child.pid,
                                     child_label=self.child_label)
            self.child.wait()  # no default kill path for an unexpected role

    def run(self):
        self.publish('standby')
        while True:
            self.check()
            try:
                arm = read_json(self.c['arm_path'])
            except (FileNotFoundError, json.JSONDecodeError):
                time.sleep(1)
                continue
            if (arm.get('allow_queue') is not True
                    or arm.get('old_queue_pid') != self.c['old_queue_pid']
                    or arm.get('old_queue_start_ticks') != self.c['old_queue_start_ticks']):
                raise RuntimeError('queue arm identity differs')
            old = identity(self.c['old_queue_pid'])
            if old is not None and old['start_ticks'] == self.c['old_queue_start_ticks']:
                raise RuntimeError('old queue is still present; serial handoff refused')
            break
        self.wait_effective(self.c['wind_run'], self.c['wind_effective_exit'], 'wind_scenario')
        self.check()
        if Path(self.c['null_run']).exists() or Path(self.c['null_effective_exit']).exists():
            raise RuntimeError('B output already exists; exclusive fresh launch required')
        self.gpu_idle()  # the spawn guard independently repeats this selected-UUID gate
        self.publish('running_null_scenario')
        # No whole-scenario wall cap. The new guard enforces each finite event
        # allowance and retains memory on a safeguard instead of killing it.
        guard_identity = self.run_child(self.c['null_guard_command'], 'null_guard')
        self.complete(self.c['null_run'], self.c['null_effective_exit'], guard_identity)
        self.publish('comparing_exports')
        self.run_child(self.c['comparison_command'], 'comparison', 120)
        self.publish('rendering_movies')
        environment = dict(os.environ, MPLCONFIGDIR=self.c['render_cache'])
        self.run_child(self.c['movies_command'], 'movies', 1800, environment)
        if not all(Path(self.c[k]).exists() for k in ('comparison_output', 'movies_output')):
            raise RuntimeError('analysis exited without its expected output paths')
        self.publish('outputs_ready_for_root_verification', outputs_ready=True,
                     comparison=self.c['comparison_output'], movies=self.c['movies_output'])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', required=True)
    args = parser.parse_args()
    config = read_json(args.config)
    lock = Path(config['state_path'] + '.lock').open('a')
    fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    queue = Queue(config)
    for sig in (signal.SIGTERM, signal.SIGHUP, signal.SIGINT):
        signal.signal(sig, lambda number, frame: setattr(queue, 'stop_signal', number))
    try:
        queue.run()
    except BaseException as exc:
        try:
            queue.best_effort_publish('stopped_or_holding', error_type=type(exc).__name__,
                                      error_detail=str(exc)[:1500])
        finally:
            queue.preserve_owned_child()
        raise


if __name__ == '__main__':
    main()
