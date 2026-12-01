"""CPU-only coordinator checks; no native model, GPU or real run paths."""
from pathlib import Path
import importlib.util
import json
import os
import signal
import subprocess
import tempfile
import threading
import time
import unittest

spec = importlib.util.spec_from_file_location('event_queue', Path(__file__).with_name('queue.py'))
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


class QueueTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix='masy_queue_fixture_')
        self.root = Path(self.temporary.name)
        self.run = self.root / 'run'
        (self.run / 'model').mkdir(parents=True)
        dummy = subprocess.Popen(['/home/okin/MAPLE/.venv/bin/python', '-I', '-B', '-c',
                                  'import time;time.sleep(.05)'])
        birth = module.identity(dummy.pid)['start_ticks']
        dummy.wait(timeout=5)
        self.dead = {'pid': dummy.pid, 'start_ticks': birth}
        self.config = dict(state_path=str(self.root / 'state.json'),
                           arm_path=str(self.root / 'arm.json'),
                           wind_run=str(self.run), null_run=str(self.root / 'null'),
                           wind_effective_exit=str(self.root / 'effective.json'),
                           null_effective_exit=str(self.root / 'null_exit.json'),
                           old_queue_pid=dummy.pid, old_queue_start_ticks=birth,
                           gpu_uuid='illustrative-unused-no-gpu', source_sha256={},
                           event_ids=['wind_1', 'water_1', 'wind_2', 'water_2'])
        self.queue = module.Queue(self.config)
        self.effective = dict(schema='masy.per_event_supervision.exit.v1',
                              success=True, reaping=dict(verified=True), model_exit_code=0,
                              model=dict(pid=dummy.pid, start_ticks=birth),
                              supervisor=dict(pid=os.getpid(),
                                              start_ticks=module.identity(os.getpid())['start_ticks']),
                              policy=dict(event_wall_s=144000, event_ids=self.config['event_ids'], fixture=False),
                              gpu_uuid=self.config['gpu_uuid'], sources_unchanged_at_exit=True,
                              ownership_assumed=True)
        self.config['wind_guard_identity'] = [self.effective['supervisor']['pid'],
                                              self.effective['supervisor']['start_ticks']]
        self.result = dict(complete=True, physical_complete=True, movie_history_complete=True,
                           accepted_events=[{'event_id': e} for e in self.config['event_ids']])
        module.write_json(self.run / 'launch.json', self.dead)
        module.write_json(self.run / 'model/result.json', self.result)

    def tearDown(self):
        self.temporary.cleanup()

    def test_native_and_effective_completion_must_both_accept(self):
        module.write_json(self.config['wind_effective_exit'], self.effective)
        self.queue.complete(self.run, self.config['wind_effective_exit'])
        for key in ('success', 'ownership_assumed', 'sources_unchanged_at_exit'):
            rejected = dict(self.effective, **{key: False})
            module.write_json(self.config['wind_effective_exit'], rejected)
            with self.assertRaises(RuntimeError):
                self.queue.complete(self.run, self.config['wind_effective_exit'])
        module.write_json(self.config['wind_effective_exit'], self.effective)
        for key in ('complete', 'physical_complete', 'movie_history_complete'):
            module.write_json(self.run / 'model/result.json', dict(self.result, **{key: False}))
            with self.assertRaises(RuntimeError):
                self.queue.complete(self.run, self.config['wind_effective_exit'])

    def test_held_first_run_never_starts_second(self):
        module.write_json(self.config['arm_path'], dict(allow_queue=True,
                          old_queue_pid=self.dead['pid'],
                          old_queue_start_ticks=self.dead['start_ticks']))
        launched = []
        self.queue.run_child = lambda *args, **kwargs: launched.append(args)
        errors = []

        def target():
            try:
                self.queue.run()
            except BaseException as exc:
                errors.append(exc)

        thread = threading.Thread(target=target)
        thread.start()
        until = time.monotonic() + 3
        while time.monotonic() < until:
            try:
                if module.read_json(self.config['state_path'])['stage'] == 'waiting_for_wind_scenario':
                    break
            except FileNotFoundError:
                pass
            time.sleep(.01)
        self.assertFalse(launched)
        module.write_json(self.config['wind_effective_exit'], dict(self.effective, success=False))
        thread.join(timeout=3)
        if thread.is_alive():
            self.queue.stop_signal = 15
            thread.join(timeout=3)
        self.assertFalse(thread.is_alive())
        self.assertTrue(errors)
        self.assertFalse(launched)

    def test_live_identity_cannot_count_as_reaped(self):
        effective = dict(self.effective, model=dict(pid=os.getpid(),
                          start_ticks=module.identity(os.getpid())['start_ticks']))
        module.write_json(self.config['wind_effective_exit'], effective)
        module.write_json(self.run / 'launch.json', effective['model'])
        with self.assertRaisesRegex(RuntimeError, 'not yet genuinely reaped'):
            self.queue.complete(self.run, self.config['wind_effective_exit'])

    def test_retired_queue_must_be_absent_before_arming(self):
        self.config.update(old_queue_pid=os.getpid(),
                           old_queue_start_ticks=module.identity(os.getpid())['start_ticks'])
        module.write_json(self.config['arm_path'], dict(allow_queue=True,
                          old_queue_pid=self.config['old_queue_pid'],
                          old_queue_start_ticks=self.config['old_queue_start_ticks']))
        with self.assertRaisesRegex(RuntimeError, 'old queue is still present'):
            self.queue.run()

    def test_mistyped_start_identity_fails_closed(self):
        module.write_json(self.config['wind_effective_exit'], self.effective)
        module.write_json(self.run / 'launch.json', dict(self.dead,
                                                       start_ticks=int(self.dead['start_ticks'])))
        with self.assertRaisesRegex(RuntimeError, 'decimal string'):
            self.queue.complete(self.run, self.config['wind_effective_exit'])

    def test_failed_publication_and_early_stop_still_wait_for_ready_then_reap_guard(self):
        ready = self.root / 'dummy_guard_ready.json'
        received = self.root / 'dummy_guard_received.txt'
        script = self.root / 'dummy_guard.py'
        script.write_text('''import json,os,signal,sys,time
from pathlib import Path
time.sleep(.25)  # No handler yet; a premature SIGTERM would terminate this dummy.
stopping=False
def hold(number, frame):
    global stopping
    stopping=True
signal.signal(signal.SIGTERM, hold)
ticks=Path('/proc/self/stat').read_text().rsplit(')',1)[1].split()[19]
Path(sys.argv[1]).write_text(json.dumps({'supervisor': {'pid':os.getpid(),'start_ticks':ticks}}))
deadline=time.monotonic()+5
while not stopping and time.monotonic()<deadline:time.sleep(.01)
if stopping:Path(sys.argv[2]).write_text('TERM received after handler installed')
sys.exit(0 if stopping else 3)
''')
        child = subprocess.Popen(['/home/okin/MAPLE/.venv/bin/python', '-I', '-B', str(script),
                                  str(ready), str(received)], start_new_session=True)
        self.queue.child = child
        self.queue.child_label = 'null_guard'
        self.queue.child_start = module.identity(child.pid)['start_ticks']
        self.config['null_guard_state'] = str(ready)

        def failed_publish(*args, **kwargs):
            raise OSError('illustrative state-write failure')

        self.queue.publish = failed_publish
        try:
            self.queue.preserve_owned_child()
            self.assertEqual(child.returncode, 0)
            self.assertTrue(received.exists())
        finally:
            if child.poll() is None:
                os.kill(child.pid, signal.SIGTERM)  # ONLY this test-created harmless dummy
            child.wait(timeout=8)


if __name__ == '__main__':
    unittest.main()
