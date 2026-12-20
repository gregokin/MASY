"""Native owning terminal-boundary restore, explicit rekey, then water2 only.

No native update function is replaced. Migration uses the old strict three-row
reader and its original caller identity; ordinary restores use the new strict
four-row reader. All actual native arrays/ledgers remain with their owners.
"""
from pathlib import Path
from dataclasses import asdict
import hashlib
import sys


def run_type(base, c, plan, plan_sha, stage, old_policy, policy):
    class AppendRun(base):
        def __init__(self, *args, **kwargs):
            self.completion_revision = None
            self.append_prepared = False
            self.append_converted = False
            super().__init__(*args, **kwargs)

        @property
        def completion(self):
            return self._native_completion

        @completion.setter
        def completion(self, value):
            if stage == 'migration':
                self._native_completion = value
                old_policy.apply(self, c.OLD_PLAN)
                from masy.paired_restart import canonical
                c.need(canonical(self.completion_revision) == canonical(plan['prefix_completion_revision']),
                       'original 100um policy identity differs before native restore')
            else:
                self._native_completion, self.completion_revision = policy.build(value, self.mask,
                    self.context.geometry, prefix_revision=plan['prefix_completion_revision'], plan_sha256=plan_sha)

        def restart_identity_fields(self):
            fields = super().restart_identity_fields()
            if stage == 'migration':
                fields.update(source_lock_sha256=c.OLD_LOCK,
                    completion_policy_revision=self.completion_revision)
            else:
                fields.update(completion_policy_revision=self.completion_revision,
                    append_schedule_revision=plan['append_schedule_revision'])
            return fields

        def profile_record(self):
            record = super().profile_record()
            if self.append_converted:
                from masy import paired_transport_balance_wtww_runner as new
                from masy import paired_terrain_runner as paired
                record.update(input_schema=new.INPUT_SCHEMA, sequence_schema=new.SEQUENCE_SCHEMA,
                    profile_sources={name: paired._read_regular(Path(new.__file__).parent / name,
                        paired.MAX_INPUT_FILE_BYTES, keep=False)[0] for name in new._SOURCES})
            return {**record, 'completion_policy_revision':self.completion_revision,
                'append_schedule_revision':plan['append_schedule_revision'],
                'append_controller_plan_sha256':plan_sha, 'append_controller_stage':stage}

        def progress(self, **extra):
            return super().progress(append_controller_plan_sha256=plan_sha,
                append_controller_stage=stage, completion_policy_revision=self.completion_revision, **extra)

        def frame(self, *args, **kwargs):
            if stage != 'migration':
                return super().frame(*args, **kwargs)

        def boundary_diagnostic(self, *args, **kwargs):
            if stage != 'migration':
                return super().boundary_diagnostic(*args, **kwargs)

        def water(self, event_id, *args, **kwargs):
            c.need(stage == 'run' and self.append_prepared and event_id == 'water_2'
                   and self.next_event_index == 3 and [r['event_id'] for r in self.accepted] == c.PREFIX,
                   'only water2 after the authenticated complete prefix may advance')
            return super().water(event_id, *args, **kwargs)

        def wind_event(self, *args, **kwargs):
            raise ValueError('the append controller never executes or replays wind')
    return AppendRun


def post_prepare(run, setup, inventory, *, c, plan, plan_sha, stage, spec, policy):
    from masy import paired_restart as restart
    from masy import paired_terrain_runner as paired
    from masy import paired_transport_balance_wtww_runner as new
    c.need(run.next_event_index == 3 and run.lineage.head.role == 'boundary'
           and float(run.lineage.head.t_s).hex() == plan['parent_time_s_hex']
           and [r['event_id'] for r in run.accepted] == c.PREFIX
           and run.parent_restart_sha256 == spec['restart_checkpoint']['sha256']
           and run.args.checkpoint_only == (stage != 'run'), 'wrong accepted boundary or transport scope')
    policy.check_topology(run)
    if stage == 'migration':
        previous = dict(run.restart_identity)
        old_selected = run.selected
        selected = new.validate_inputs(plan['inputs']['path'], plan['inputs']['sha256'])
        # Only the run-owned immutable input copy moves. No parent file or saved
        # payload is rewritten. Every unchanged physical case file is rechecked.
        c.need(selected[1]['genesis'] == old_selected[1]['genesis']
               and selected[1]['controls'] == old_selected[1]['controls']
               and set(selected[1]['files']) == set(old_selected[1]['files']), 'physical inputs changed during append')
        for rel, digest in old_selected[1]['files'].items():
            if rel != 'scenario.csv':
                c.need(selected[1]['files'].get(rel) == digest, 'append changed a physical input: ' + rel)
        (run.out / 'inputs').rename(run.out / 'inputs_prefix_LOCAL_ONLY')
        root, manifest, _ = paired.freeze_inputs(selected, run.out / 'inputs', validator=new.validate_inputs)
        sequence = paired.parse_sequence((root / 'scenario.csv').read_bytes(), 'wind',
            input_schema=manifest['schema'], files=manifest['files'])
        c.need(sequence['events'][:3] == run.sequence['events']
               and all(sequence[k] == v for k,v in run.sequence.items() if k not in ('schema','events')),
               'append changed original sequence controls or prefix')
        c.need(sequence['water_duration_s'] == plan['water_duration_s']
               and sequence['water_intensity_mm_h'] == plan['water_intensity_mm_h'],
               'actual water2 forcing differs from the approved storm')
        run.selected = selected
        run.validate_inputs = new.validate_inputs
        run.args.inputs, run.args.inputs_sha256 = plan['inputs']['path'], plan['inputs']['sha256']
        run.sequence, run.profile, run.schedule_contract = sequence, new.PROFILE, new.TransportBalanceWtwwRun.schedule_contract
        run._native_completion, run.completion_revision = policy.build(run._native_completion,
            run.mask, run.context.geometry, prefix_revision=plan['prefix_completion_revision'], plan_sha256=plan_sha)
        run.restart_identity = {**previous, 'source_lock_sha256':plan['lock']['sha256'],
            'input_manifest_sha256':plan['inputs']['sha256'], 'profile':new.PROFILE,
            'input_schema':new.INPUT_SCHEMA, 'sequence_schema':new.SEQUENCE_SCHEMA,
            'sequence_sha256':restart.digest(restart.canonical(sequence)),
            'completion_policy_revision':run.completion_revision,
            'append_schedule_revision':plan['append_schedule_revision']}
        run.append_converted = True
        setup = {**setup, **run.profile_record(), 'sequence':sequence,
            'prefix_completion_policy_revision':plan['prefix_completion_revision'],
            'append_schedule_transition':dict(parent_checkpoint=plan['parent_checkpoint'],
                previous_identity_sha256=restart.digest(restart.canonical(previous)),
                new_identity_sha256=restart.digest(restart.canonical(run.restart_identity)),
                physical_events_executed=False, physical_state_changed=False,
                history_kind='metadata_only_no_frames', history_source_outputs=run.restart_parent_outputs)}
    else:
        c.need(restart.canonical(run.restart_identity['completion_policy_revision']) == restart.canonical(run.completion_revision)
               and run.restart_identity.get('append_schedule_revision') == plan['append_schedule_revision']
               and setup.get('append_schedule_revision') == plan['append_schedule_revision'],
               'ordinary cold identity does not match the appended native policy')
    c.need(asdict(run.completion) == run.completion_revision['effective_native_policy'], 'actual native policy differs')
    restart.check_schedule(dict(identity=run.restart_identity, setup=setup, epoch=run.restart_epoch,
        state={'accepted':run.accepted}, next_event_index=3), run.sequence)
    run.check_boundary(run.lineage.head)
    run.append_prepared = True
    return {**setup, **run.profile_record()}, inventory


def worker_main(argv, contract_path, contract_sha, plan_path, plan_sha, stage, spec_path, spec_sha):
    import types
    raw = Path(contract_path).read_bytes()
    if hashlib.sha256(raw).hexdigest() != contract_sha or Path(contract_path).is_symlink():
        raise ValueError('append contract source differs')
    c = types.ModuleType('_append_contract_worker'); c.__file__ = contract_path
    sys.modules[c.__name__] = c; exec(compile(raw, contract_path, 'exec'), c.__dict__)
    c.need(stage in ('migration','preflight','run'), 'unknown append stage')
    plan = c.recheck(plan_path, plan_sha)
    spec = c.stage_spec(spec_path, spec_sha, plan, stage)
    from masy import triplet_current_terrain_runtime as rt, triplet_runtime as tr, triplet_lock as tl
    path, sha, entry, args_json, cache = argv
    c.need(plan['lock'] == dict(path=path,sha256=sha) and entry == c.ENTRY
           and sys.pycache_prefix == cache and not any(Path(cache).iterdir()), 'cold source/cache binding differs')
    lock = rt.verify(path, expected_sha256=sha, current_refs=True)
    c.need(entry in lock['qualification']['entrypoints'], 'unqualified append entrypoint')
    tr.install_prefix(tl.import_prefix(lock))
    source, _ = rt.verify_imports(lock)
    from masy import paired_transport_balance_wtw_runner as old, paired_transport_balance_wtww_runner as new
    from masy import paired_terrain_runner as paired
    tr._check_import_sources(lock, sys.modules, rt._RUNTIME.refused_families, rt._RUNTIME.refused_detail)
    context = rt._context(path, sha, source, lock)
    actual_args = tl._json(args_json)
    c.need(actual_args == c.native_args(spec,plan), 'native stage arguments differ')
    controls = c.CONTROL
    budget_path = c.OLD / 'controls/budget_base.py'
    budget = c.module(budget_path, plan['control_sources'][str(budget_path)], '_append_accepted_budget')
    old_path = c.OLD / 'controls/completion_policy.py'
    old_policy = c.module(old_path, plan['control_sources'][str(old_path)], '_append_prefix_completion')
    policy_path = controls / 'completion_policy.py'
    policy = c.module(policy_path, plan['control_sources'][str(policy_path)], '_append_water2_completion')
    record = dict(schema='masy.append_water2_execution_budget.v1', plan=dict(path=plan_path,sha256=plan_sha),
        controller=dict(path=str(Path(__file__).resolve()),sha256=plan['control_sources'][str(Path(__file__).resolve())]),
        original_max_event_calls=7200, effective_max_event_calls=72000,
        effective_event_wall_s=720000, effective_movie_max_frames=2048, effective_movie_max_bytes=4 << 30,
        effective_water_journal_max_bytes=16 << 30, physical_update_laws_unchanged=True,
        native_completion_policy_unchanged=False, imported_prefix=c.PREFIX, remaining_events=['water_2'])
    native = old if stage == 'migration' else new
    cls = old.TransportBalanceWtwRun if stage == 'migration' else new.TransportBalanceWtwwRun
    base = budget.budget_run_type(cls,record,lambda:c.recheck(plan_path,plan_sha))
    candidate = run_type(base,c,plan,plan_sha,stage,old_policy,policy)
    original_prepare = paired._prepare
    prepared = []
    def controlled_prepare(run):
        c.need(not prepared, 'prepare called more than once')
        setup, inventory = original_prepare(run)
        result = post_prepare(run,setup,inventory,c=c,plan=plan,plan_sha=plan_sha,stage=stage,spec=spec,policy=policy)
        prepared.append(True)
        return result
    paired._prepare = controlled_prepare
    try:
        result = native._main(actual_args,context,candidate)
    finally:
        paired._prepare = original_prepare
    c.need(prepared == [True], 'actual controlled native prepare did not complete exactly once')
    context.recheck(); c.recheck(plan_path,plan_sha)
    c.need(result is None or type(result) is int, 'native exit status must be int or None')
    return 0 if result is None else result
