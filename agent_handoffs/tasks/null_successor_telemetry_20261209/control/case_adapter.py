"""Reuse the original immutable null-case APIs with an effective predecessor gate.

The old helper's predecessor names its superseded spawn guard. Only that gate
is replaced: actual attach completion plus original-parent wait is rederived.
The original specification, inputs, initial checkpoint and native API calls are
unchanged. No monkeypatching of native modules and no physical implementation.
"""
from pathlib import Path
import argparse
import json
import predecessor as pred

CASE_IO = pred.ROOT / 'tripled_rain_pair_20261207/case_io.py'
CASE_IO_SHA = '5ea8c33b77667b303a6f6dc6426405b950973134faf524a9c9c6969117537ecb'
SPEC = pred.ROOT / 'tripled_rain_pair_20261207/null_1080/spec_LOCAL_ONLY.json'
SPEC_SHA = '7b42f225dc58594daeb534a588a23357da0e11e7f2860756b28953a621743367'


def main(argv=None):
    p = argparse.ArgumentParser(allow_abbrev=False)
    p.add_argument('--mode', choices=('inputs', 'checkpoint', 'validate', 'production'), required=True)
    p.add_argument('--checkpoint-only', action='store_true')
    p.add_argument('--spec', required=True)
    p.add_argument('--spec-sha256', required=True)
    p.add_argument('--checkpoint-only-sha256')
    p.add_argument('--run')
    a = p.parse_args(argv)
    pred.require(Path(a.spec) == SPEC and a.spec_sha256 == SPEC_SHA, 'original qualified null spec required')
    pred.require(a.checkpoint_only == (a.mode == 'checkpoint'), 'checkpoint mode/flag mismatch')
    pred.require((a.run is not None) == (a.mode == 'production')
        and (a.checkpoint_only_sha256 is not None) == (a.mode == 'validate'), 'mode arguments mismatch')
    c = pred.pinned(CASE_IO, CASE_IO_SHA, 'null_successor_original_case_io')
    spec = c.load_spec(a.spec, a.spec_sha256)
    expected = dict(run_dir=str(pred.RUN), lock_sha256=pred.LOCK_SHA,
        input_manifest_sha256=pred.INPUT_SHA, initial_full_holder_digest_sha256=pred.HOLDER_SHA)
    pred.require(spec['physical_uuid'] == pred.UUID
        and all(spec['predecessor'][k] == v for k, v in expected.items()), 'predecessor/spec identity mismatch')
    verified = pred.verify()  # before any GPU bootstrap, filesystem mutation or launch
    lock, runtime = c.bootstrap(spec)
    if a.mode == 'inputs':
        facts = c.validate_inputs(spec, lock)
        print(json.dumps(dict(accepted=True, mode='inputs', wrote_nothing=True, predecessor=verified, **facts)))
        return 0
    if a.mode == 'validate':
        c.sha_field(a.checkpoint_only_sha256, '--checkpoint-only-sha256')
        receipt = c.validate_checkpoint(spec, lock, a.checkpoint_only_sha256)
        path = Path(spec['paths']['validation_receipt'])
        with path.open('x') as handle:
            json.dump(receipt, handle, sort_keys=True, indent=2, default=str)
            handle.write('\n')
        path.chmod(0o444)
        print(json.dumps(dict(accepted=True, path=str(path), sha256=c.digest(path), predecessor=verified)))
        return 0
    if a.mode == 'checkpoint':
        run = Path(spec['paths']['preflight_run'])
        run.mkdir(mode=0o700)
    else:
        run = Path(a.run).resolve(strict=True)
        pred.require(str(run) == spec['paths']['production_run'], 'fresh declared production directory required')
    c.launch(spec, runtime, a.mode, str(run))  # original exec-in-place bootstrap
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
