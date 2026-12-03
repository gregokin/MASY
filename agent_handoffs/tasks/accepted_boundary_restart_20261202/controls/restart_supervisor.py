"""Project a verified accepted prefix for the existing per-event supervisor.

The saved progress remains truthful and unchanged. The supervisor times only
remaining events from the new process launch, preserving its real GPU/source,
CPU/RSS/log checks, signal ownership, pause accounting and genuine reaping.
No supervisor file used by an old/running job is edited.
"""
from pathlib import Path
import argparse
import hashlib
import importlib.util
import json
import os
import stat
import sys

SCHEDULE=('wind_1','water_1','wind_2','water_2')
MAX_BYTES=8<<20


def verified_bytes(path,sha256,limit=MAX_BYTES):
    fd=os.open(path,os.O_RDONLY|os.O_NOFOLLOW)
    with os.fdopen(fd,'rb') as handle:
        first=os.fstat(handle.fileno())
        if not stat.S_ISREG(first.st_mode) or first.st_size>limit:raise ValueError('bounded regular source/checkpoint required')
        raw=handle.read(limit+1)
        last=os.fstat(handle.fileno())
    stamp=lambda s:(s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns,s.st_ctime_ns)
    if stamp(first)!=stamp(last) or len(raw)>limit or hashlib.sha256(raw).hexdigest()!=sha256:raise ValueError('source/checkpoint changed')
    return raw


def projected_metadata_class(supervisor,accepted_prefix):
    prefix=tuple(accepted_prefix)
    if prefix!=SCHEDULE[:len(prefix)] or len(prefix)>=len(SCHEDULE):raise ValueError('an unfinished ordered paired prefix is required')
    remaining=SCHEDULE[len(prefix):]
    class RemainingMetadata(supervisor.RunMetadata):
        def __init__(self,run_dir,event_ids):
            if tuple(event_ids)!=remaining:raise supervisor.MetadataError('guard event roster differs from checkpoint remainder')
            super().__init__(run_dir,SCHEDULE)
        def poll(self):
            accepted,mtimes,errors=super().poll()
            if accepted is not None:
                if len(accepted)<len(prefix):
                    accepted=None  # early startup before native restoration is published
                elif tuple(accepted[:len(prefix)])!=prefix:
                    errors.append('restart accepted prefix differs from verified checkpoint')
                    accepted=None
                else:accepted=accepted[len(prefix):]
            if self.native is not None:
                self.native['restart_monitor']=dict(known_accepted_prefix=list(prefix),remaining_event_ids=list(remaining))
            return accepted,{k:v for k,v in mtimes.items() if k in remaining},errors
    return RemainingMetadata


def main(argv=None):
    ap=argparse.ArgumentParser(allow_abbrev=False)
    ap.add_argument('--supervisor',required=True);ap.add_argument('--supervisor-sha256',required=True)
    ap.add_argument('--restart-envelope',required=True);ap.add_argument('--restart-sha256',required=True)
    ap.add_argument('--config',required=True)
    args=ap.parse_args(argv)
    envelope=json.loads(verified_bytes(args.restart_envelope,args.restart_sha256))
    cursor=envelope['next_event_index']
    prefix=tuple(v['event_id'] for v in envelope['state']['accepted'])
    if type(cursor)is not int or cursor!=len(prefix) or prefix!=SCHEDULE[:cursor] or not 0<=cursor<len(SCHEDULE) or envelope['head']['role']!='boundary':
        raise ValueError('restart checkpoint has no eligible accepted event prefix')
    config=json.loads(Path(args.config).read_bytes())
    if config['event_ids']!=list(SCHEDULE[cursor:]):raise ValueError('supervision must time the remaining events only')
    verified_bytes(args.supervisor,args.supervisor_sha256)
    spec=importlib.util.spec_from_file_location('masy_restart_owned_supervisor',args.supervisor)
    supervisor=importlib.util.module_from_spec(spec);sys.modules[spec.name]=supervisor;spec.loader.exec_module(supervisor)
    supervisor.RunMetadata=projected_metadata_class(supervisor,prefix)
    supervisor.EVENT_IDS=SCHEDULE[cursor:]
    return supervisor.main(['--mode','spawn','--config',args.config])


if __name__=='__main__':raise SystemExit(main())
