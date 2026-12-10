"""Fresh owned three-event supervision; accepted telemetry/resource logic reused.

The one private imported vendor instance is bound to wind_1, water_1, wind_2.
No existing supervisor module, source, configuration or process is changed.
"""
from pathlib import Path
import argparse
import hashlib
import sys
import types

BASE = Path('/home/okin/MASY/agent_handoffs/tasks/null_successor_telemetry_20261209/control/spawn_guard.py')
BASE_SHA = '9ef3561a77d07ae6b0a8df9f167377732452188f78940911e21fa984d8425765'
raw = BASE.read_bytes()
if hashlib.sha256(raw).hexdigest() != BASE_SHA:
    raise RuntimeError('accepted fresh-spawn supervisor source changed')
v = types.ModuleType('wind_loss_fresh_spawn_vendor')
v.__file__ = str(BASE)
sys.modules[v.__name__] = v
exec(compile(raw, str(BASE), 'exec'), v.__dict__)
s = v.s
TASK = Path(__file__).resolve().parent.parent
EVENTS = ('wind_1', 'water_1', 'wind_2')
FOUR = ('wind_1', 'water_1', 'wind_2', 'water_2')
UUID = 'GPU-5c8bd3d4-2885-82c6-a0f0-ad2b7f87b871'
ENTRY = 'masy.paired_shallow_wind_loss_wtw_runner:main'
POLICY = dict(event_wall_s=144000, aggregate_cpu_soft_s=576000, aggregate_cpu_hard_s=576010,
              rss_limit_bytes=6 << 30, driver_device_limit_mib=11136, per_log_limit_bytes=4 << 20)
ENVIRONMENT = dict(PATH='/home/okin/MAPLE/.venv-cupy/bin:/usr/lib/wsl/lib:/usr/bin:/bin',
    LC_ALL='C.UTF-8', CUDA_VISIBLE_DEVICES=UUID, OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1',
    PYTHONUNBUFFERED='1', PYTHONFAULTHANDLER='1', PYTHONDONTWRITEBYTECODE='1')
if s.EVENT_IDS != FOUR or s.PRODUCTION_POLICY != POLICY:
    raise RuntimeError('unmodified accepted production vendor required')
s.EVENT_IDS = EVENTS


class Supervisor(v.SpawnSupervisor):
    def _view(self):
        d = super()._view()
        path = str(Path(__file__).resolve())
        d['supervisor'].update(adapter_source=path,
            adapter_source_sha256=self.cfg.expected_sha256.get(path),
            fresh_spawn_source_sha256=BASE_SHA)
        return d


def validate_config(doc, config_path, config_sha256):
    """Refuse every launch outside this authorized new GPU0 three-event run."""
    c = s.build_config(doc, 'spawn', config_path=str(config_path), config_sha256=config_sha256)
    spec = TASK / 'scenario_spec_LOCAL_ONLY.json'
    expected = c.expected_sha256
    sources = (Path(__file__).resolve(), BASE, v.RECOVERY, v.r.BASE,
               TASK / 'launch_bound_case.py', TASK / 'source_acceptance.json',
               TASK / 'control_acceptance.json', TASK / 'full_preflight_verification_LOCAL_ONLY.json',
               TASK / 'short_restart_verification_LOCAL_ONLY.json', spec)
    for source in sources:
        key = str(source)
        if key not in expected or s.sha256_file(key) != expected[key]:
            raise s.Refusal('required source/qualification pin missing or changed: ' + key)
    command = ['/home/okin/MAPLE/.venv/bin/python', '-B', str(TASK/'launch_bound_case.py'),
        '--spec', str(spec), '--spec-sha256', expected[str(spec)], '--run-dir', '{run}',
        '--entrypoint', ENTRY]
    if (c.run_dir != str(TASK/'full_wtw_01_LOCAL_ONLY') or c.gpu_uuid != UUID
            or c.state_path != str(TASK/'guard_state_LOCAL_ONLY.json')
            or c.exit_path != str(TASK/'guard_exit_LOCAL_ONLY.json')
            or c.entry != ENTRY or c.command != command or c.event_ids != EVENTS
            or c.environment != ENVIRONMENT
            or any(doc.get(k) != n for k, n in POLICY.items())):
        raise s.Refusal('configuration outside authorized GPU0 water-loss experiment')
    return c


def main(argv=None):
    p = argparse.ArgumentParser(allow_abbrev=False)
    p.add_argument('--config', required=True)
    p.add_argument('--config-sha256', required=True)
    a = p.parse_args(argv)
    path = Path(a.config)
    if path != TASK/'guard_config_LOCAL_ONLY.json':
        raise s.Refusal('only the new water-loss experiment configuration')
    body = s.read_bounded(str(path), s.MAX_SMALL_JSON_BYTES)
    if hashlib.sha256(body).hexdigest() != a.config_sha256:
        raise s.Refusal('configuration SHA256 mismatch')
    config = validate_config(v.r.strict_json(body), path, a.config_sha256)
    return Supervisor(config, install_signal_handlers=True).run()


if __name__ == '__main__':
    raise SystemExit(main())
