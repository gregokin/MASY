"""Independent streaming native payload/metadata/accounting verification; no transport."""
from pathlib import Path
import argparse
import copy
import hashlib
import json
import numpy as np


def main():
    from contract import read,sha,need,publish,recheck,stage_spec,TASK
    from masy import paired_restart as r
    ap = argparse.ArgumentParser(allow_abbrev=False)
    ap.add_argument('--spec',required=True)
    ap.add_argument('--spec-sha256',required=True)
    args = ap.parse_args()
    spec0 = read(args.spec,args.spec_sha256);planref = spec0['plan']
    plan = recheck(planref['path'],planref['sha256']);stage = spec0['stage']
    need(stage in ('migration','preflight'),'checkpoint-only stage required')
    spec = stage_spec(args.spec,args.spec_sha256,plan,stage)
    run = Path(spec['run_dir']);launch = read(run / 'launch_LOCAL_ONLY.json')
    need(launch.get('reaped') is True and type(launch.get('exit_code')) is int
         and launch['exit_code'] == 0 and launch.get('timed_out') is False,
         'genuine successful checkpoint-only child wait required')
    check = read(run / 'model/checkpoint_only.json')
    need(check['physical_event_executed'] is False and check['next_event_index'] == 3
         and check['time_s_hex'] == plan['parent_time_s_hex'] and check['next_event'] == 'water_2',
         'checkpoint-only stage advanced or replayed a physical event')
    leftref = spec['restart_checkpoint'];rightref = {k:check['checkpoint'][k] for k in ('path','sha256')}
    left,lr,ln = r.read_restart(leftref['path'],leftref['sha256'])
    right,rr,rn = r.read_restart(rightref['path'],rightref['sha256'])
    need(right['parent_envelope_sha256'] == leftref['sha256'] and left['epoch'] == right['epoch']
         and left['head'] == right['head'] and left['next_event_index'] == right['next_event_index'] == 3,
         'native head, cursor, parent or epoch changed')
    need(lr == rr and left['initial_inventory_hex'] == right['initial_inventory_hex'],
         'original receipts or initial inventory changed')
    for key,value in left['state'].items():
        expected = value
        if key == 'counters' and stage == 'preflight':
            expected = {**value,'movie_frames':value['movie_frames'] + 1}
        need(right['state'][key] == expected,'wrapper accounting/counters differ: ' + key)
    def native(root,envelope):
        from maple_syrup import floating_boundary_checkpoint_cuda as native_codec
        meta = native_codec.read_accepted_boundary_manifest(root,envelope['identity'],
            envelope['native']['manifest_sha256'])
        need(meta['manifest_sha256'] == envelope['native']['manifest_sha256'],'native manifest differs')
        for name,ref in meta['files'].items():
            need(Path(name).name == name,'native payload must be a local basename')
            p = root / name
            # Native files may be larger than metadata caps. Hash in bounded chunks.
            need(not p.is_symlink() and p.is_file() and p.stat().st_size == ref['size'],'native payload size differs')
            before = p.stat(); h = hashlib.sha256()
            with p.open('rb') as f:
                for block in iter(lambda:f.read(1 << 20),b''):h.update(block)
            after = p.stat()
            need((before.st_ino,before.st_size,before.st_mtime_ns,before.st_ctime_ns)
                 == (after.st_ino,after.st_size,after.st_mtime_ns,after.st_ctime_ns)
                 and h.hexdigest() == ref['sha256'],'native payload changed: ' + name)
        return meta
    a,b = native(ln,left),native(rn,right)
    count = 0
    for name in ('native_bed.npz','boundary_state.npz'):
        with np.load(ln/name,allow_pickle=False) as old,np.load(rn/name,allow_pickle=False) as new:
            need(set(old.files) == set(new.files),'native array census changed')
            for key in old.files:
                x,y = old[key],new[key]
                need(x.dtype == y.dtype and x.shape == y.shape and x.tobytes() == y.tobytes(),
                     'physical native array differs: ' + name + ':' + key)
                count += 1
    groups = ['dims','config','root','bed','routing','head','wind_context','arrays']
    for key in groups + ['source','kernel','runtime','profile','array_backend','hydraulic_backend','bed_storage']:
        need(a[key] == b[key],'native physical/source/kernel/runtime group changed: ' + key)
    need(count == 49,'unexpected owning native array census')
    identity = right['identity'];revision = identity['completion_policy_revision']
    need(identity['source_lock_sha256'] == plan['lock']['sha256']
         and identity['input_manifest_sha256'] == plan['inputs']['sha256']
         and revision['controller_plan_sha256'] == planref['sha256']
         and revision['max_excess_depth_m'] == 2e-4 and revision['mean_excess_depth_m'] == 1e-4/300
         and revision['applied_event_ids'] == ['water_2']
         and revision['prefix_completion_revision'] == plan['prefix_completion_revision'],
         'effective append policy/source identity differs')
    if stage == 'migration':
        from masy import paired_transport_balance_wtww_runner as new
        expected = {**left['identity'],'source_lock_sha256':plan['lock']['sha256'],
            'input_manifest_sha256':plan['inputs']['sha256'],'profile':new.PROFILE,
            'input_schema':new.INPUT_SCHEMA,'sequence_schema':new.SEQUENCE_SCHEMA,
            'sequence_sha256':r.digest(r.canonical(right['setup']['sequence'])),
            'completion_policy_revision':revision,'append_schedule_revision':plan['append_schedule_revision']}
        need(identity == expected,'identity changed beyond the named source/schedule/policy migration')
        need(right['setup']['sequence']['events'][:3] == left['setup']['sequence']['events'],
             'original prefix schedule changed')
        need(revision['prefix_completion_revision'] == plan['prefix_completion_revision'],'original water1 policy lost')
        need(right['setup']['source_migration'] == left['setup']['source_migration'],
             'historical source migration chain lost')
    else:
        need(left['identity'] == identity,'ordinary cold identity changed')
    refusals = []
    native_refusals = []
    from maple_syrup import floating_boundary_checkpoint_cuda as native_codec
    for field in ('source_lock_sha256','input_manifest_sha256','profile','sequence_sha256','completion_policy_revision'):
        wrong = copy.deepcopy(identity)
        if field == 'completion_policy_revision':wrong[field]['max_excess_depth_m'] = 1e-4
        else:wrong[field] = 'wrong' if field == 'profile' else '0' * 64
        try:r.read_restart(rightref['path'],rightref['sha256'],expected_identity=wrong)
        except r.RestartError:refusals.append(field)
        else:raise ValueError('wrong caller identity was accepted: ' + field)
        try:native_codec.read_accepted_boundary_manifest(rn,wrong,right['native']['manifest_sha256'])
        except native_codec.AcceptedBoundaryCheckpointError:native_refusals.append(field)
        else:raise ValueError('owning native manifest accepted a wrong identity: ' + field)
    history = run / 'model/surface_history_LOCAL_ONLY/index.jsonl'
    rows = [json.loads(line) for line in history.read_text().splitlines()] if history.exists() else []
    need(len(rows) == (0 if stage == 'migration' else 1),'metadata-only stage wrote physical history')
    proof = dict(verified=True,stage=stage,controller_plan=planref,
        parent_checkpoint=plan['parent_checkpoint'],source_checkpoint=leftref,new_checkpoint=rightref,
        bitwise_equal_native_arrays=count,equal_native_metadata_groups=len(groups),physical_metadata_groups=groups,
        native_and_wrapper_receipts_unchanged=True,source_kernel_runtime_unchanged=True,
        physical_events_executed=False,earlier_events_replayed=False,
        parent_envelope_and_epoch_verified=True,wrong_identity_refusals_verified=True,
        refused_identity_fields=refusals,native_manifest_refused_identity_fields=native_refusals,
        native_manifest_wrong_identity_refusals_verified=True,
        prefix_event_ids=['wind_1','water_1','wind_2'])
    target = TASK / (stage + '_verification_LOCAL_ONLY.json')
    print(json.dumps(publish(target,proof)))


if __name__ == '__main__':
    main()
