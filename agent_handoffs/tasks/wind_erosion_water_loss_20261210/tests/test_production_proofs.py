"""Synthetic proof-binding checks; no process, model or GPU execution."""
from pathlib import Path
import hashlib
import importlib.util
import json
import tempfile
import unittest
from unittest.mock import patch

SPEC=importlib.util.spec_from_file_location('water_loss_launch_proofs',
    Path(__file__).resolve().parents[1]/'launch_production.py')
p=importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(p)


def write(path,doc):
    body=json.dumps(doc).encode();path.write_bytes(body)
    return hashlib.sha256(body).hexdigest()


class ProofTests(unittest.TestCase):
    def fixture(self,root,cause=None):
        pins={};lock=root/'lock.json'
        sources=dict(masy_commit='a'*40,native_commit='b'*40)
        committed={'masy':dict(commit=sources['masy_commit']),
                   'syrup':dict(commit='c'*40 if cause=='commit' else sources['native_commit'])}
        lock_sha=write(lock,dict(qualification=dict(sources=committed)))
        pins[str(lock)]=lock_sha
        cp=dict(path=str(root/'initial.json'),sha256='d'*64)
        full=dict(verified=True,source_lock_sha256=lock_sha,input_manifest_sha256='e'*64,
                  initial_checkpoint=cp)
        short=dict(verified=True,source_lock_sha256=lock_sha)
        if cause=='unverified':short['verified']=False
        if cause=='short_lock':short['source_lock_sha256']='f'*64
        if cause=='input':full['input_manifest_sha256']='f'*64
        fpath=root/'full_preflight_verification_LOCAL_ONLY.json'
        spath=root/'short_restart_verification_LOCAL_ONLY.json'
        pins[str(fpath)]=write(fpath,full);pins[str(spath)]=write(spath,short)
        doc=dict(lock=dict(path=str(lock),sha256=lock_sha),inputs=dict(sha256='e'*64),
                 preflight_proof=dict(path=str(fpath),sha256=pins[str(fpath)]),initial_checkpoint=cp)
        if cause=='proof_path':doc['preflight_proof']['path']=str(root/'other.json')
        spec=root/'scenario_spec_LOCAL_ONLY.json';pins[str(spec)]=write(spec,doc)
        return pins,sources

    def test_successful_bound_proofs_pass_without_launching(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);pins,sources=self.fixture(root)
            with patch.object(p,'TASK',root):p.qualification(pins,sources)

    def test_rehashed_but_unsuccessful_stale_or_different_source_proofs_refuse(self):
        for cause in ('unverified','short_lock','input','proof_path','commit'):
            with self.subTest(cause=cause),tempfile.TemporaryDirectory() as temp:
                root=Path(temp);pins,sources=self.fixture(root,cause)
                with patch.object(p,'TASK',root),self.assertRaises(RuntimeError):
                    p.qualification(pins,sources)


if __name__=='__main__':unittest.main()
