"""Finish ONLY the preserved failed handler, then verify its original parent's wait.

Requires independent fatal-handler completion acceptance. Never launches/restarts a model,
changes a control or sends TERM/KILL. Errors restore the original sticky hold.
"""
from pathlib import Path
import argparse
import datetime
import hashlib
import json
import os
import signal
import time

TASK = Path(__file__).resolve().parent.parent
OLD = TASK.parent / 'reboot_handoff_20261215'
RUN = OLD / 'full_restart_01_LOCAL_ONLY'
PARENT = (7333, '106020')
MODEL = (7336, '106044')
CONFIG = '81d48507f7c86a0da3baacec12bda6db83778d63da39a73fbe0f02d239e6f0c6'
CHECKPOINT = '05a1a863f39d5c460d3450a95889c25b904fadb63b3fb82c1388ab94410ebb5d'
PARENT_STOP_WALL_S = 5
HANDLER_WALL_S = 120
REAP_WALL_S = 30


def need(value, why):
    if not value:
        raise RuntimeError(why)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def proc(identity):
    path = Path('/proc') / str(identity[0])
    try:
        fields = (path / 'stat').read_text().rsplit(')', 1)[1].split()
    except FileNotFoundError:
        return None
    need(fields[19] == identity[1], 'process birth identity changed')
    return dict(state=fields[0], ppid=int(fields[1]), pgid=int(fields[2]))


def main():
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument('--acceptance-sha256', required=True)
    args = parser.parse_args()
    acceptance = TASK / 'failed_case_finish_acceptance_LOCAL_ONLY.json'
    need(sha(acceptance) == args.acceptance_sha256, 'explicit cleanup acceptance changed')
    accepted = read(acceptance)
    need(accepted['accepted'] is True and accepted['unresolved_blocking_findings'] == [] and
         accepted['purpose'] == 'finish_verified_failure_handler_before_authorized_restart',
         'independent fatal-handler completion acceptance required')
    for ref in accepted['references']:
        need(sha(ref['path']) == ref['sha256'], 'accepted source/evidence changed')
    need(sha(OLD / 'guard_config_LOCAL_ONLY.json') == CONFIG, 'old guard configuration changed')
    for name, value in read(OLD / 'guard_config_LOCAL_ONLY.json')['expected_sha256'].items():
        need(sha(name) == value, 'old pinned source/evidence changed: ' + name)
    checkpoint = RUN / 'model/restart/after_01_wind_1.json'
    need(sha(checkpoint) == CHECKPOINT, 'accepted wind handoff changed')
    failure_path = RUN / 'model/failure.json'
    failure = read(failure_path)
    need(failure['error_type'] == 'PairedRunError' and failure['error_code'] == 'water_incomplete' and
         failure['error_detail'] == 'water_incomplete: the native event execution cap was reached; a cap is not completion' and
         failure['diagnostics_pending'] is True and
         failure['active_event'] == 'water_1' and failure['physical_complete'] is False and
         [r['event_id'] for r in failure['accepted_events']] == ['wind_1'], 'different failure or handler state')
    guard = read(OLD / 'guard_state_LOCAL_ONLY.json')
    need(guard['status'] == 'paused:native_failure_record_present' and guard['pause']['stop_confirmed'],
         'original failed model is not in its expected sticky hold')
    child, parent = proc(MODEL), proc(PARENT)
    need(child and child['state'] == 'T' and child['ppid'] == PARENT[0] and child['pgid'] == MODEL[0] and
         parent and parent['state'] not in ('T', 't', 'Z', 'X'), 'original parent/child custody differs')
    need(not (RUN / 'exit.json').exists() and not (OLD / 'guard_exit_LOCAL_ONLY.json').exists(),
         'original model has already exited; no signal sent')
    baseline_progress = sha(RUN / 'model/progress.json')
    need(hasattr(os, 'pidfd_open') and hasattr(signal, 'pidfd_send_signal'), 'birth-bound pidfd signaling required')
    output = TASK / 'failed_case_finish_01_LOCAL_ONLY'
    output.mkdir(exist_ok=False)
    stopped, actions, journal_errors = [], [], []
    for signum in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(signum, lambda n, frame: stopped.append(n))
    parent_fd, model_fd = os.pidfd_open(PARENT[0]), os.pidfd_open(MODEL[0])
    parent_stopped = child_continued = False
    success, error = False, None
    start = time.monotonic()

    def emit(identity, fd, signum, purpose, *, require_journal=True):
        nonlocal parent_stopped, child_continued
        need(proc(identity) is not None, 'bound signal target disappeared')
        signal.pidfd_send_signal(fd, signum)
        # Signal delivery changes custody before any fallible journal operation.
        if identity == PARENT:
            parent_stopped = signum == signal.SIGSTOP
        elif identity == MODEL:
            child_continued = signum == signal.SIGCONT
        actions.append(dict(pid=identity[0], start_ticks=identity[1], signal=signal.Signals(signum).name,
                            purpose=purpose, utc=datetime.datetime.now(datetime.timezone.utc).isoformat()))
        try:
            (output / 'actions_LOCAL_ONLY.json').write_text(json.dumps(actions, indent=2) + '\n')
        except OSError as exc:
            journal_errors.append(str(exc))
            if require_journal:
                raise

    try:
        emit(PARENT, parent_fd, signal.SIGSTOP, 'temporarily prevent original guard re-pausing failed handler')
        deadline = time.monotonic() + PARENT_STOP_WALL_S
        while proc(PARENT)['state'] != 'T':
            need(time.monotonic() < deadline and not stopped, 'old parent stop not confirmed')
            time.sleep(.05)
        need(proc(MODEL)['state'] == 'T' and sha(checkpoint) == CHECKPOINT, 'custody or checkpoint changed')
        emit(MODEL, model_fd, signal.SIGCONT, 'finish only the already-failed diagnostic handler and fatal exit')
        deadline = time.monotonic() + HANDLER_WALL_S
        while True:
            state = proc(MODEL)
            if state is None or state['state'] in ('Z', 'X'):
                break
            need(time.monotonic() < deadline and not stopped, 'failed handler did not exit within bounded allowance')
            need(sha(checkpoint) == CHECKPOINT and sha(RUN / 'model/progress.json') == baseline_progress,
                 'unexpected model progression after recorded fatal exception')
            time.sleep(.1)
        emit(PARENT, parent_fd, signal.SIGCONT, 'allow genuine original Popen parent to reap its failed child')
        deadline = time.monotonic() + REAP_WALL_S
        while not (RUN / 'exit.json').exists() or not (OLD / 'guard_exit_LOCAL_ONLY.json').exists():
            need(time.monotonic() < deadline and not stopped, 'original-parent wait receipt not available')
            time.sleep(.1)
        original = read(RUN / 'exit.json')
        final = read(OLD / 'guard_exit_LOCAL_ONLY.json')
        need(original.get('pid') == MODEL[0] and str(original.get('start_ticks')) == MODEL[1] and
             original.get('reaped') is True and type(original.get('exit_code')) is int and
             original['exit_code'] != 0, 'original Popen did not record the expected failed-child wait')
        need(final['reaping']['verified'] is True and final['reaping']['method'] == 'supervisor_popen_wait',
             'guard does not verify genuine original-parent reaping')
        need(proc(MODEL) is None and sha(checkpoint) == CHECKPOINT, 'old process remains or handoff changed')
        success = True
    except BaseException as exc:
        error = str(exc)
        raise
    finally:
        # On every error, restore old custody/hold; never kill either process.
        restoration_errors = []
        if not success:
            try:
                state = proc(MODEL)
                if child_continued and state is not None and state['state'] not in ('Z', 'X'):
                    emit(MODEL, model_fd, signal.SIGSTOP, 'restore preserved native hold after cleanup refusal',
                         require_journal=False)
            except BaseException as exc:
                restoration_errors.append('model hold: '+str(exc))
            finally:
                # Parent restoration must run even if the child exited or
                # its signal/journal operation failed during the first step.
                try:
                    state = proc(PARENT)
                    if parent_stopped and state is not None and state['state'] not in ('Z', 'X'):
                        emit(PARENT, parent_fd, signal.SIGCONT, 'restore original guard ownership after cleanup refusal',
                             require_journal=False)
                except BaseException as exc:
                    restoration_errors.append('original parent: '+str(exc))
        os.close(model_fd)
        os.close(parent_fd)
        (output / 'result_LOCAL_ONLY.json').write_text(json.dumps(dict(
            complete=success, genuine_original_parent_reaping=success, physical_completion_claimed=False,
            error=error, received_signals=stopped, actions=actions, journal_errors=journal_errors,
            restoration_errors=restoration_errors, wall_s=time.monotonic()-start,
            old_checkpoint_sha256=sha(checkpoint), model_restart_or_dispatch=0,
            utc=datetime.datetime.now(datetime.timezone.utc).isoformat()), indent=2) + '\n')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
