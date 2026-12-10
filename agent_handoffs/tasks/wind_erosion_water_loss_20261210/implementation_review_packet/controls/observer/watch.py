"""Read-only evidence watch for the new GPU0 net-erosion water-loss rerun.

Reuses the accepted fresh-spawn evidence/notification implementation. It never
signals a model, launches another scenario or changes guard/model controls.
"""
from pathlib import Path
import hashlib
import sys
import types

BASE = Path('/home/okin/MASY/agent_handoffs/tasks/null_successor_telemetry_20261209/observer/watch.py')
BASE_SHA = '06f1c6e6a10bedfc9b07a1f6a7e73a7258b2e6f9f4a02a9c656c0fb916a91be7'
raw = BASE.read_bytes()
if hashlib.sha256(raw).hexdigest() != BASE_SHA:
    raise RuntimeError('accepted fresh-spawn observer changed')
n = types.ModuleType('wind_loss_fresh_spawn_observer')
n.__file__ = str(BASE)
sys.modules[n.__name__] = n
exec(compile(raw, str(BASE), 'exec'), n.__dict__)

TASK = Path(__file__).resolve().parent.parent
n.TASK = TASK
n.OUTPUT_DIR = TASK/'observer'
n.SCHEMA = 'masy.wind_erosion_water_loss_watch.v1'
n.CASE_ID = '5cm_net_erosion_water_loss'
n.RUN = str(TASK/'full_wtw_01_LOCAL_ONLY')
n.UUID = 'GPU-5c8bd3d4-2885-82c6-a0f0-ad2b7f87b871'
n.PROFILE = 'masy.paired_shallow_wind_loss_wtw_runner.cuda.v1'
n.EVENTS = ['wind_1', 'water_1', 'wind_2']
n.v.SCHEMA = n.SCHEMA


def bind_identity():
    """Match independently prepared run inputs, not a mutable active checkout."""
    runtime = n.v.read_json(TASK/'runtime_01_LOCAL_ONLY/prepared.json', optional=False)
    inputs = n.v.read_json(TASK/'full_input_ref_LOCAL_ONLY.json', optional=False)
    ref = runtime['lock']
    lock_path = Path(ref['path'])
    if (lock_path != TASK/'runtime_01_LOCAL_ONLY/code/triplet_lock.json'
            or Path(inputs['path']) != TASK/'full_inputs_01_LOCAL_ONLY'):
        raise ValueError('exact new-task runtime and input paths required')
    if hashlib.sha256(n.v.read_bytes(lock_path)).hexdigest() != ref['sha256']:
        raise ValueError('runtime lock differs from the independently prepared reference')
    if hashlib.sha256(n.v.read_bytes(Path(inputs['path'])/'input_manifest.json')).hexdigest() != inputs['sha256']:
        raise ValueError('input manifest differs from the independently prepared reference')
    n.LOCK, n.INPUTS = ref['sha256'], inputs['sha256']


def callback_message(config, kind, alert, storage_error=None):
    location = ('Read '+str(alert) if storage_error is None
                else 'Watch evidence could not be persisted: '+storage_error[:800])
    message = ('Authorized 5 cm net-erosion water-loss GPU0 watch: '+kind+'. '+location
        +'. Independently verify actual native/guard evidence, identities, source/input policy, '
        +'water and sediment budgets, and genuine original Popen reaping. This alert alone is '
        +'not physical completion or native failure. Acknowledge in '
        +str(n.OUTPUT_DIR/'watch_notification_ack_LOCAL_ONLY.json')+'. ')
    if kind == 'completion_evidence':
        message += ('After independently verifying all three events physically complete, prepare the scenario '
            +'movies and sediment-export report, separately reporting wind_erosion_loss_m3. '
            +'Preserve old failed runs and every GPU1 process/source lock. Do not dispatch another model.')
    else:
        message += ('Diagnose and report the concrete native error, guard or monitoring cause. '
            +'Do not resume, restart, alter controls or affect GPU1 because of this alert.')
    return message


n.callback_message = callback_message
n.v.callback_message = callback_message


def main(argv=None):
    bind_identity()
    return n.main(argv)


if __name__ == '__main__':
    raise SystemExit(main())
