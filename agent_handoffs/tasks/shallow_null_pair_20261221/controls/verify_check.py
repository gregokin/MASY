"""Owning restart readers and local payload comparison; never transports."""
from pathlib import Path
import argparse
import copy
import hashlib
import json
import sys
from contract import TASK,LOCK,LOCK_SHA,EVENTS,read,sha,publish,need


def imports():
    lock=read(LOCK,LOCK_SHA)
    sys.dont_write_bytecode=True
    sys.path[:0]=[str(Path(lock['objects'][x]['path'])/'source/src') for x in ('masy','syrup','maple','leaf')]


def authenticated(ref):
    from masy import paired_restart as r
    from maple_syrup import floating_boundary_checkpoint_cuda as codec
    envelope,receipts,root=r.read_restart(ref['path'],ref['sha256'])
    meta=codec.read_accepted_boundary_manifest(root,envelope['identity'],envelope['native']['manifest_sha256'])
    for name,row in meta['files'].items():
        p=root/name;need(Path(name).name==name and p.is_file() and not p.is_symlink(),'unsafe native payload')
        before=p.stat();h=hashlib.sha256()
        with p.open('rb') as f:
            for b in iter(lambda:f.read(1 << 20),b''):h.update(b)
        after=p.stat()
        need((before.st_ino,before.st_size,before.st_mtime_ns,before.st_ctime_ns)==
             (after.st_ino,after.st_size,after.st_mtime_ns,after.st_ctime_ns)
             and before.st_size==row['size'] and h.hexdigest()==row['sha256'],'native payload authentication failed')
    return envelope,receipts,root,meta


def compare_payload(leftref,rightref):
    import numpy as np
    left,lr,ln,a=authenticated(leftref);right,rr,rn,b=authenticated(rightref)
    need(left['identity']==right['identity'] and left['head']==right['head'] and lr==rr
        and left['epoch']==right['epoch'] and left['next_event_index']==right['next_event_index']
        and left['initial_inventory_hex']==right['initial_inventory_hex'],'cold restore changed native identity/accounting')
    for key,value in left['state'].items():
        expected={**value,'movie_frames':value['movie_frames']+1} if key=='counters' else value
        need(right['state'][key]==expected,'cold restore changed wrapper accounting: '+key)
    count=0
    for name in ('native_bed.npz','boundary_state.npz'):
        with np.load(ln/name,allow_pickle=False) as x,np.load(rn/name,allow_pickle=False) as y:
            need(set(x.files)==set(y.files),'native array census changed')
            for key in x.files:
                u,v=x[key],y[key]
                need(u.dtype==v.dtype and u.shape==v.shape and u.tobytes()==v.tobytes(),'cold restore changed native array: '+key)
                count+=1
    groups=['dims','config','root','bed','routing','head','wind_context','arrays',
        'source','kernel','runtime','profile','array_backend','hydraulic_backend','bed_storage']
    for key in groups:need(a[key]==b[key],'native metadata changed: '+key)
    refusals=[]
    from masy import paired_restart as r
    from maple_syrup import floating_boundary_checkpoint_cuda as codec
    for field in ('source_lock_sha256','input_manifest_sha256','profile','sequence_sha256','null_comparison_completion'):
        wrong=copy.deepcopy(right['identity'])
        if field=='null_comparison_completion':wrong[field]['maximum_excess_depth_by_event_m']['water_2']=1e-4
        else:wrong[field]='wrong' if field=='profile' else '0'*64
        try:r.read_restart(rightref['path'],rightref['sha256'],expected_identity=wrong)
        except r.RestartError:pass
        else:raise ValueError('wrapper accepted wrong identity: '+field)
        try:codec.read_accepted_boundary_manifest(rn,wrong,right['native']['manifest_sha256'])
        except codec.AcceptedBoundaryCheckpointError:pass
        else:raise ValueError('native accepted wrong identity: '+field)
        refusals.append(field)
    return dict(bitwise_equal_native_arrays=count,equal_native_metadata_groups=groups,
        wrong_identity_refusals=refusals,checkpoint=rightref,initial_checkpoint=leftref)


def successful(run):
    launch=read(run/'launch_LOCAL_ONLY.json')
    need(launch.get('reaped') is True and launch.get('exit_code')==0 and launch.get('termination_reason') is None,
         'successful actual parent wait required')


def check_result(run):
    successful(run)
    result=read(run/'model/result.json')
    need(result['complete'] is True and result['physical_complete'] is True
        and result['movie_history_complete'] is True
        and [x['event_id'] for x in result['accepted_events']]==EVENTS
        and result['sediment_budget']['closes_within_native_bounds'] is True
        and result['prefix_accounting_complete'] is True and result['water_reset'] is False,
        'genuine four-event physical completion/accounting required')
    authenticated(result['last_checkpoint'])
    for row in result['wind']['receipts']:
        occurrence=row['occurrence']
        # Exact forcing is also checked by the input reader and native setup.
        need(row['declared_duration_s']==.2,'short occurrence duration changed')
        need(all(float.fromhex(v)==0 for v in row['wind_receipt']['classes']['boundary_export_hex']),
            'null wind unexpectedly exported sediment')
    for occ in result['water']['occurrences']:
        pol=occ.get('completion_policy')
        if pol is not None:
            expected=2e-4 if occ['event_id']=='water_2' else 1e-4
            need(pol['max_depth_m']==expected,'wrong per-event completion policy')
    return result


def main():
    p=argparse.ArgumentParser();p.add_argument('role',choices=('preflight','short'))
    p.add_argument('--first',required=True);p.add_argument('--second',required=True)
    args=p.parse_args();imports()
    first,second=Path(args.first),Path(args.second)
    need(all(p.parent==TASK and p.resolve()==p for p in (first,second)),'checks must stay in task outputs')
    if args.role=='preflight':
        a,b=first,second
        successful(a);successful(b)
        x=read(a/'model/checkpoint_only.json');y=read(b/'model/checkpoint_only.json')
        for check in (x,y):need(check['physical_event_executed'] is False
            and check['next_event_index']==0 and check['time_s_hex']==float(0).hex(),'preflight advanced a physical event')
        record=compare_payload(x['checkpoint'],y['checkpoint'])
        setup=read(a/'model/setup.json')
        need(setup['n_active']==46646 and setup['shape']==[259,202],'wrong full domain')
        need(setup['genesis']['manifest_sha256']=='6357061dba88e3d5692e11ad4cee674ac0f4b277f2f1e556bb4532dd4f23a9d2',
            'wrong original 5cm genesis')
        record.update(verified=True,physical_events_executed=[],source_lock_sha256=LOCK_SHA,
            full_domain_n_active=setup['n_active'],initial_full_holder_digest=setup['initial_full_holder_digest'])
    else:
        a=check_result(first);b=check_result(second)
        need(a['realized_native_clocks']==b['realized_native_clocks'],'restart changed physical clocks')
        need(a['water']['per_event']==b['water']['per_event'],'restart changed event accounting')
        need(a['water']['native_lifecycle_ledger']==b['water']['native_lifecycle_ledger'],'restart changed water ledger')
        record=dict(verified=True,native_events=EVENTS,restart_from='after water1; null2/water2 only',
            exact_clocks_and_event_water_accounting=True,source_lock_sha256=LOCK_SHA,
            imported_real_wind_prefix=False,full_native_result=str(first/'model/result.json'))
    publish(TASK/(args.role+'_verification_LOCAL_ONLY.json'),record)
    print(json.dumps(record))


if __name__=='__main__':main()
