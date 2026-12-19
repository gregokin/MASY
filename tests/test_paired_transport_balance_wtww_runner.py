"""The appended-water four-event family is explicit, closed and never a relabelled three-event run.

CPU-only source/metadata checks: sequence parsing, input admission, profile and
caller identity, the scalar restart envelope, family-mixing refusals and the
wind-erosion-loss scalar key. Native checkpoint calls in the save/restore check
are explicit mocks: nothing here runs transport, water, a GPU, a native restore or
a saved model state, and no physical completion, native qualification or
scientific claim is made. Root owns the real cold restore and native gates.
"""
from fractions import Fraction
import copy
import hashlib
import inspect
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from masy import paired_restart as restart
from masy import paired_shallow_wind_loss_wtw_runner as wind_loss
from masy import paired_shallow_wtw_runner as shallow
from masy import paired_source_migration as migration
from masy import paired_terrain_runner as paired
from masy import paired_transport_balance_wtw_runner as transport
from masy import paired_transport_balance_wtww_runner as wtww
from masy import paired_wtw_runner as wtw
from test_paired_wtw import (BOTH, CONTROLS, CONTROL_VALUES, ROW1, ROW2, ROW3, V1, V2, WTW, envelope, legacy_envelope,
                             write_inputs)
from test_paired_shallow_wind_loss_wtw import envelope as wind_loss_envelope
from test_paired_shallow_wind_loss_wtw import inputs as wtw3_inputs
from test_paired_shallow_wind_loss_wtw import policy_fields, receipts_for

ROW4 = b'water_2,water,\n'
WTWW = b'# schema=masy.bare_shallow_wind_water_wind_water_sequence.v1\n' + CONTROLS + ROW1 + ROW2 + ROW3 + ROW4
FOUR_ROWS = [dict(event_id="wind_1", event_type="wind", event_file="wind_1.yaml"),
             dict(event_id="water_1", event_type="water", event_file=""),
             dict(event_id="wind_2", event_type="wind", event_file="wind_2.yaml"),
             dict(event_id="water_2", event_type="water", event_file="")]


def parsed():
    return paired.parse_sequence(WTWW, "wind", input_schema=wtww.INPUT_SCHEMA, files=BOTH)


def inputs(root, mode="remove_net_erosion", *, edit=None, **kwargs):
    """A real manifest over real wind/sequence bytes; soil, plane and case bodies are labelled placeholders."""
    kwargs.setdefault("schema", wtww.INPUT_SCHEMA)
    kwargs.setdefault("scenario", WTWW)
    root, _ = write_inputs(root, **kwargs)
    path = root / "input_manifest.json"
    value = json.loads(path.read_text())
    value["controls"].update(soil=dict(paired.SHALLOW_SOIL_CONTROLS), wind_soil_water_policy=mode)
    if edit is not None:
        edit(value["controls"])
    raw = json.dumps(value).encode()
    path.write_bytes(raw)
    return root, hashlib.sha256(raw).hexdigest()


def identity(sequence=None, mode="remove_net_erosion", purpose="production"):
    sequence = parsed() if sequence is None else sequence
    return dict(schema="masy.paired_restart_identity.v1", source_lock_sha256="e" * 64, input_manifest_sha256="f" * 64,
                genesis_manifest_sha256="a" * 64, sequence_sha256=restart.digest(restart.canonical(sequence)),
                profile=wtww.PROFILE, input_schema=wtww.INPUT_SCHEMA, sequence_schema=wtww.SEQUENCE_SCHEMA,
                soil_policy=dict(paired.SHALLOW_SOIL_CONTROLS), numerical_source_migration_purpose=purpose,
                **policy_fields(mode))


def wtww_envelope(cursor=3, mode="remove_net_erosion", purpose="production"):
    sequence = parsed()
    value = envelope(cursor, sequence=sequence, identity=identity(sequence, mode, purpose), rows=paired.WTWW_EVENT_ROWS)
    value["setup"].update(policy_fields(mode))
    value["state"]["wind_erosion_loss_m3"] = 0.0
    return value


def prefix_envelope(cursor=3):
    """The three-event transport-balance layout of the current run's prefix (scalar fixture only)."""
    value = wind_loss_envelope(cursor)
    value["identity"].update(profile=transport.PROFILE, numerical_source_migration_purpose="production")
    return value


def reseal(value):
    value["identity"]["sequence_sha256"] = restart.digest(restart.canonical(value["setup"]["sequence"]))


def run_for(sequence, *, mode="remove_net_erosion", selected=None, cls=wtww.TransportBalanceWtwwRun):
    run = object.__new__(cls)
    run.sequence = sequence
    run.wind_boundary_kwargs(dict(wind_soil_water_policy=mode))
    run.selected = selected
    return run


def declared(cls):
    return {k for k in vars(cls) if k == "__init__" or not (k.startswith("__") and k.endswith("__"))}


class FamilyConstantTests(unittest.TestCase):
    def test_new_family_is_distinct_and_old_constants_are_unchanged(self):
        self.assertEqual(wtww.PROFILE, "masy.paired_transport_balance_wtww_runner.cuda.v1")
        self.assertEqual(wtww.INPUT_SCHEMA, "masy.paired_bare_inputs.shallow_wind_loss_wtww.v1")
        self.assertEqual(wtww.SEQUENCE_SCHEMA, "masy.bare_shallow_wind_water_wind_water_sequence.v1")
        self.assertEqual(wtww.EVENT_IDS, ("wind_1", "water_1", "wind_2", "water_2"))
        self.assertEqual((wtww.PREFIX_EVENT_IDS, wtww.APPENDED_EVENT_IDS), (("wind_1", "water_1", "wind_2"), ("water_2",)))
        self.assertEqual((restart.TRANSPORT_BALANCE_WTWW_PROFILE, restart.SHALLOW_WIND_LOSS_WTWW_INPUT_SCHEMA,
                          restart.WTWW_SEQUENCE_SCHEMA), (wtww.PROFILE, wtww.INPUT_SCHEMA, wtww.SEQUENCE_SCHEMA))
        # The three-event and historical constants are the reference values.
        self.assertEqual(restart._WTW_EVENTS, ("wind_1", "water_1", "wind_2"))
        self.assertEqual(restart._EVENTS, ("wind_1", "water_1", "wind_2", "water_2"))
        self.assertEqual(paired.WTW_EVENT_ROWS, (("wind_1", "wind"), ("water_1", "water"), ("wind_2", "wind")))
        self.assertEqual(paired.WTW_INPUT_SCHEMAS, ("masy.paired_bare_inputs.wtw.v1", "masy.paired_bare_inputs.shallow_wtw.v1",
                                                    "masy.paired_bare_inputs.shallow_wind_loss_wtw.v1"))
        self.assertEqual(paired.WTW_SEQUENCE_SCHEMA, "masy.bare_wind_water_wind_sequence.v1")
        self.assertEqual((wtw.EVENT_IDS, transport.EVENT_IDS), (restart._WTW_EVENTS, restart._WTW_EVENTS))
        self.assertEqual(transport.PROFILE, "masy.paired_transport_balance_wtw_runner.cuda.v1")
        self.assertNotIn(wtww.INPUT_SCHEMA, paired.WTW_INPUT_SCHEMAS)
        # Wind-loss accounting is admitted; the numerical-source migration family is not widened.
        for profile in (restart.SHALLOW_WIND_LOSS_WTW_PROFILE, restart.TINY_SOIL_WIND_LOSS_WTW_PROFILE,
                        restart.TRANSPORT_BALANCE_WTW_PROFILE, wtww.PROFILE):
            self.assertTrue(restart.wind_loss_profile(profile))
        self.assertTrue(restart.numerical_wind_loss_profile(restart.TINY_SOIL_WIND_LOSS_WTW_PROFILE))
        self.assertTrue(restart.numerical_wind_loss_profile(restart.TRANSPORT_BALANCE_WTW_PROFILE))
        self.assertFalse(restart.numerical_wind_loss_profile(wtww.PROFILE))
        for profile in (None, restart.WTW_PROFILE, restart.SHALLOW_WTW_PROFILE, "other"):
            self.assertFalse(restart.wind_loss_profile(profile))

    def test_thin_subclass_reuses_the_actual_parent_authorities(self):
        cls, parent = wtww.TransportBalanceWtwwRun, transport.TransportBalanceWtwRun
        self.assertTrue(issubclass(cls, parent))
        for name in ("wind_api", "soil_configuration", "validate_initial_soil_depth", "validate_water_soil_depth",
                     "water_cumulative", "wind_boundary_kwargs", "wind_handoff_kwargs", "inspect_finalized_wind",
                     "wind_event", "storm", "water", "recession", "hydraulic_control", "configure_parser"):
            with self.subTest(name=name):
                self.assertIs(getattr(cls, name), getattr(parent, name))
        self.assertIs(cls.validate_live.__func__, parent.validate_live.__func__)
        self.assertIs(cls.soil_configuration, shallow.ShallowWtwRun.soil_configuration)
        self.assertIs(cls.wind_boundary_kwargs, wind_loss.ShallowWindLossWtwRun.wind_boundary_kwargs)
        self.assertIs(cls.wind_event, paired._Run.wind_event)
        self.assertEqual(declared(cls), {"profile", "validate_inputs", "schedule_contract", "__init__", "validate_arguments",
                                         "_check_schedule", "restart_identity_fields", "profile_record"})
        # The three-event classes keep exactly their reference members.
        self.assertEqual(declared(wtw.WtwRun), {"profile", "validate_inputs", "__init__", "profile_record"})
        self.assertNotIn("schedule_contract", declared(parent))
        from masy import paired_transport_balance_wtw_wind as adapter
        self.assertIs(cls.wind_api(None), adapter)
        adapter.require_release_pin()
        self.assertEqual((wtww.QualificationTransportBalanceWtwwRun.execution_purpose, cls.execution_purpose),
                         ("qualification", "production"))
        self.assertEqual(wtww.QualificationTransportBalanceWtwwRun.physical_uuid, transport.QUALIFICATION_UUID)
        with self.assertRaisesRegex(ValueError, "genuine cold terrain runtime"):
            wtww.main([], runtime=object())


class SequenceTests(unittest.TestCase):
    def parse(self, raw=WTWW, kind="wind", schema=wtww.INPUT_SCHEMA, files=BOTH):
        return paired.parse_sequence(raw, kind, input_schema=schema, files=files)

    def test_exact_four_rows_with_the_existing_controls(self):
        got = self.parse()
        self.assertEqual(got, dict(CONTROL_VALUES, events=FOUR_ROWS, schema=wtww.SEQUENCE_SCHEMA))
        self.assertEqual(tuple(e["event_id"] for e in got["events"]), wtww.EVENT_IDS)
        # Historical v1/v2 results remain exactly as before.
        self.assertNotIn("schema", paired.parse_sequence(V1, "wind"))
        self.assertEqual(paired.parse_sequence(V2, "wind", input_schema=paired.CURRENT_INPUT_SCHEMA, files=BOTH)["schema"],
                         paired.PER_EVENT_SEQUENCE_SCHEMA)

    def test_malformed_missing_extra_and_exchanged_rows_are_refused(self):
        edits = ((ROW4, b''), (ROW4, ROW4 + ROW4), (ROW4, ROW4 + b'wind_3,wind,wind_2.yaml\n'), (ROW3, b''),
                 (ROW2, b''), (ROW1, b''), (ROW4, b'water_2,water,wind_2.yaml\n'), (ROW4, b'water_2,wind,\n'),
                 (ROW4, b'water_3,water,\n'), (ROW4, b'water_2,water\n'), (ROW4, b'water_2,water,,\n'),
                 (ROW1, b'wind_1,wind,wind_2.yaml\n'), (ROW3, b'wind_2,wind,wind_1.yaml\n'), (ROW1, b'wind_1,wind,wind.yaml\n'),
                 (ROW3, b'wind_2,wind,null.yaml\n'), (ROW3, b'wind_2,wind,case/wind_2.yaml\n'),
                 (b'water_wind_water_sequence.v1\n', b'water_wind_water_sequence.v2\n'))
        for old, new in edits:
            self.assertIn(old, WTWW)
            with self.subTest(new=new), self.assertRaises(paired.PairedRunError):
                self.parse(WTWW.replace(old, new, 1))
        with self.assertRaises(paired.PairedRunError):
            self.parse(WTWW[:-1])  # unterminated
        with self.assertRaises(paired.PairedRunError):  # water_2 moved before wind_2
            self.parse(WTWW.replace(ROW3 + ROW4, ROW4 + ROW3))

    def test_schema_confusion_is_refused_in_both_directions(self):
        with self.assertRaises(paired.PairedRunError):
            paired.parse_sequence(WTWW, "wind")
        for schema in (None, paired.INPUT_SCHEMA, paired.CURRENT_INPUT_SCHEMA, *paired.WTW_INPUT_SCHEMAS,
                       "masy.paired_bare_inputs.shallow_wind_loss_wtww.v2"):
            with self.subTest(schema=schema), self.assertRaises(paired.PairedRunError):
                self.parse(schema=schema)
        for raw in (WTW, V1, V2, WTW + ROW4):  # never padded, truncated or relabelled into this family
            with self.subTest(raw=raw[:40]), self.assertRaises(paired.PairedRunError):
                self.parse(raw)
        four_under_wtw_name = WTWW.replace(b'masy.bare_shallow_wind_water_wind_water_sequence.v1',
                                           paired.WTW_SEQUENCE_SCHEMA.encode(), 1)
        self.assertIn(b'# schema=' + paired.WTW_SEQUENCE_SCHEMA.encode() + b'\n', four_under_wtw_name)
        for schema in (wtww.INPUT_SCHEMA, *paired.WTW_INPUT_SCHEMAS):
            with self.subTest(four=schema), self.assertRaises(paired.PairedRunError):
                self.parse(four_under_wtw_name, schema=schema)

    def test_two_distinct_wind_records_and_the_wind_scenario_are_required(self):
        for files in (None, {}, {"wind_1.yaml": "1" * 64}, {"wind_2.yaml": "2" * 64},
                      {**BOTH, "wind.yaml": "3" * 64}, {**BOTH, "null.yaml": "3" * 64}):
            with self.subTest(files=files), self.assertRaises(paired.PairedRunError):
                self.parse(files=files)
        with self.assertRaises(paired.PairedRunError):
            self.parse(kind="null")


class InputAdmissionTests(unittest.TestCase):
    def test_manifest_admitted_only_under_its_own_schema_for_both_policies(self):
        for mode in paired.WIND_SOIL_WATER_POLICIES:
            with self.subTest(mode=mode), TemporaryDirectory() as tmp:
                root, sha = inputs(tmp, mode)
                _root, record, _sha = wtww.validate_inputs(root, sha)
                self.assertEqual(record["schema"], wtww.INPUT_SCHEMA)
                self.assertEqual(record["controls"]["wind_soil_water_policy"], mode)
                self.assertEqual(record["controls"]["soil"], paired.SHALLOW_SOIL_CONTROLS)
                self.assertTrue({"wind_1.yaml", "wind_2.yaml"} <= set(record["files"]))
                self.assertFalse({"wind.yaml", "null.yaml"} & set(record["files"]))
                self.assertIs(wtww.TransportBalanceWtwwRun.validate_inputs, wtww.validate_inputs)
                for old in (transport.TransportBalanceWtwRun.validate_inputs, wind_loss.validate_inputs,
                            shallow.validate_inputs, wtw.validate_inputs, paired.validate_inputs,
                            lambda r, s: paired.validate_inputs(r, s, schema=paired.CURRENT_INPUT_SCHEMA)):
                    with self.assertRaises(paired.PairedRunError):
                        old(root, sha)

    def test_new_validator_refuses_the_three_event_manifest(self):
        with TemporaryDirectory() as tmp:
            root, sha = wtw3_inputs(tmp)
            transport.TransportBalanceWtwRun.validate_inputs(root, sha)  # the reference family still admits it
            with self.assertRaises(paired.PairedRunError):
                wtww.validate_inputs(root, sha)

    def test_missing_or_altered_soil_policy_and_hybrid_inputs_are_refused(self):
        def drop(key):
            return lambda c: c.pop(key)
        cases = dict(
            no_soil=dict(edit=drop("soil")),
            other_soil=dict(edit=lambda c: c.update(soil=dict(paired.SHALLOW_SOIL_CONTROLS, bottom_drainage="open"))),
            no_policy=dict(edit=drop("wind_soil_water_policy")),
            bad_policy=dict(mode="carry_with_sediment"),
            nonstring_policy=dict(mode=True),
            extra_control=dict(edit=lambda c: c.update(max_excess_depth_m=2e-4)),
            no_hydraulics=dict(edit=drop("hydraulics")),
            three_event_sequence=dict(scenario=WTW),
            v2_sequence=dict(scenario=V2),
            placeholder_sequence=dict(scenario=b"labelled validator fixture\n"),
            null_scenario=dict(kind="null"),
            reusable_wind_declared=dict(names=(*paired.WTW_REQUIRED_FILES, "wind.yaml")),
            null_declared=dict(names=(*paired.WTW_REQUIRED_FILES, "null.yaml")),
            missing_second=dict(names=tuple(n for n in paired.WTW_REQUIRED_FILES if n != "wind_2.yaml")),
            legacy_required_set=dict(names=paired.REQUIRED_FILES))
        for label, kwargs in cases.items():
            with self.subTest(label=label), TemporaryDirectory() as tmp:
                root, sha = inputs(tmp, **kwargs)
                with self.assertRaises(paired.PairedRunError):
                    wtww.validate_inputs(root, sha)

    def test_changed_or_exchanged_wind_bytes_are_refused(self):
        with TemporaryDirectory() as tmp:
            root, sha = inputs(tmp)
            (root / "wind_2.yaml").write_bytes((root / "wind_1.yaml").read_bytes())
            with self.assertRaisesRegex(paired.PairedRunError, "wind_2.yaml"):
                wtww.validate_inputs(root, sha)


class ProfileRecordTests(unittest.TestCase):
    def test_profile_record_names_the_four_rows_and_bindings(self):
        for cls, purpose in ((wtww.TransportBalanceWtwwRun, "production"),
                             (wtww.QualificationTransportBalanceWtwwRun, "qualification")):
            with self.subTest(purpose=purpose):
                record = run_for(parsed(), cls=cls).profile_record()
                self.assertEqual(record["declared_event_ids"], list(wtww.EVENT_IDS))
                self.assertEqual((record["declared_event_count"], record["terminal_event_id"]), (4, "water_2"))
                self.assertEqual((record["input_schema"], record["sequence_schema"]), (wtww.INPUT_SCHEMA, wtww.SEQUENCE_SCHEMA))
                self.assertEqual(record["soil_policy"], paired.SHALLOW_SOIL_CONTROLS)
                self.assertIs(record["partial_layer_diffusion_equivalence"], False)
                self.assertEqual(record["wind_soil_water_policy"], "remove_net_erosion")
                self.assertEqual(record["wind_soil_water_policy_sha256"],
                                 restart.digest(restart.canonical(record["wind_soil_water_policy_record"])))
                self.assertEqual(record["numerical_source_patch"], migration.TRANSPORT_PATCH_ID)
                self.assertEqual(record["numerical_source_migration_purpose"], purpose)
                self.assertEqual(set(record["profile_sources"]), set(wtww._SOURCES))
                self.assertEqual(record["profile_sources"]["paired_transport_balance_wtww_runner.py"],
                                 hashlib.sha256(Path(wtww.__file__).read_bytes()).hexdigest())
                json.dumps(record, allow_nan=False)

    def test_profile_record_refuses_other_sequences(self):
        three = paired.parse_sequence(WTW, "wind", input_schema=paired.SHALLOW_WIND_LOSS_WTW_INPUT_SCHEMA, files=BOTH)
        v2 = paired.parse_sequence(V2, "wind", input_schema=paired.CURRENT_INPUT_SCHEMA, files=BOTH)
        for label, other in dict(three=three, v2=v2, v1=paired.parse_sequence(V1, "wind"), none=None,
                                 five=dict(parsed(), events=FOUR_ROWS + [FOUR_ROWS[0]]),
                                 dropped=dict(parsed(), events=FOUR_ROWS[:3]),
                                 swapped_file=dict(parsed(), events=[FOUR_ROWS[0], FOUR_ROWS[1],
                                                                     dict(FOUR_ROWS[2], event_file="wind_1.yaml"), FOUR_ROWS[3]])).items():
            with self.subTest(label=label), self.assertRaises(paired.PairedRunError):
                run_for(other).profile_record()

    def test_old_profiles_refuse_the_four_rows_and_the_hook_is_closed(self):
        for cls in (transport.TransportBalanceWtwRun, wind_loss.ShallowWindLossWtwRun):
            with self.subTest(cls=cls.__name__), self.assertRaisesRegex(paired.PairedRunError, "resolved another sequence"):
                run_for(parsed(), cls=cls).profile_record()
        run = object.__new__(wtw.WtwRun)
        run.sequence = parsed()
        with self.assertRaises(paired.PairedRunError):
            run.profile_record()
        run.sequence = paired.parse_sequence(WTW, "wind", input_schema=paired.WTW_INPUT_SCHEMA, files=BOTH)
        self.assertEqual(run.profile_record()["declared_event_count"], 3)  # the default contract is unchanged
        for contract in ((paired.PER_EVENT_SEQUENCE_SCHEMA, paired.CURRENT_INPUT_SCHEMA, wtww.EVENT_IDS),
                         list((wtww.SEQUENCE_SCHEMA, wtww.INPUT_SCHEMA, wtww.EVENT_IDS)),
                         (wtww.SEQUENCE_SCHEMA, paired.SHALLOW_WIND_LOSS_WTW_INPUT_SCHEMA, wtww.EVENT_IDS),
                         (paired.WTW_SEQUENCE_SCHEMA, paired.WTW_INPUT_SCHEMA, wtw.EVENT_IDS)):
            other = type("UndeclaredContractRun", (wtw.WtwRun,), dict(schedule_contract=contract))
            probe = object.__new__(other)
            probe.sequence = parsed()
            with self.subTest(contract=contract), self.assertRaisesRegex(paired.PairedRunError, "undeclared schedule"):
                probe.profile_record()


class CallerIdentityTests(unittest.TestCase):
    def test_identity_fields_bind_schedule_soil_policy_and_retain_purpose(self):
        with TemporaryDirectory() as tmp:
            root, sha = inputs(tmp)
            selected = wtww.validate_inputs(root, sha)
            fields = {}
            for cls, purpose in ((wtww.TransportBalanceWtwwRun, "production"),
                                 (wtww.QualificationTransportBalanceWtwwRun, "qualification")):
                fields[purpose] = run_for(parsed(), selected=selected, cls=cls).restart_identity_fields()
                self.assertEqual(fields[purpose][wtww.PURPOSE_KEY], purpose)
            got = fields["production"]
            self.assertEqual((got["profile"], got["input_schema"], got["sequence_schema"]),
                             (wtww.PROFILE, wtww.INPUT_SCHEMA, wtww.SEQUENCE_SCHEMA))
            self.assertEqual(got["soil_policy"], paired.SHALLOW_SOIL_CONTROLS)
            self.assertEqual({k: got[k] for k in restart._WIND_POLICY_KEYS}, policy_fields("remove_net_erosion"))
            self.assertNotEqual(restart.canonical(fields["production"]), restart.canonical(fields["qualification"]))
            # Merged as native _prepare does, the result is exactly the closed restart family.
            base = dict(schema="masy.paired_restart_identity.v1", sequence_sha256=restart.digest(restart.canonical(parsed())))
            record = dict(identity={**base, **got}, setup=dict(sequence=parsed(), **policy_fields("remove_net_erosion")),
                          epoch={"kind": "original", "prefix_accounting_complete": True})
            self.assertEqual(restart.schedule_events(record), wtww.EVENT_IDS)

    def test_identity_fields_refuse_missing_or_mismatched_bindings(self):
        with TemporaryDirectory() as tmp, TemporaryDirectory() as tmp3:
            root, sha = inputs(tmp)
            selected = wtww.validate_inputs(root, sha)
            three = transport.TransportBalanceWtwRun.validate_inputs(*wtw3_inputs(tmp3))
            cases = dict(no_selected=dict(selected=None), three_event_inputs=dict(selected=three),
                         policy_rebound=dict(selected=selected, mode="preserve"))
            for label, kwargs in cases.items():
                with self.subTest(label=label), self.assertRaises(paired.PairedRunError):
                    run_for(parsed(), **kwargs).restart_identity_fields()
            three_seq = paired.parse_sequence(WTW, "wind", input_schema=paired.SHALLOW_WIND_LOSS_WTW_INPUT_SCHEMA, files=BOTH)
            with self.assertRaises(paired.PairedRunError):
                run_for(three_seq, selected=selected).restart_identity_fields()

    def test_migration_and_replay_entries_are_refused(self):
        plain = SimpleNamespace(migration=None, migration_sha256=None, checkpoint_only=False, restart_from=None,
                                legacy_wind2_evidence=None, replay_reference=None)
        wtww.TransportBalanceWtwwRun.validate_arguments(plain)
        migrate = SimpleNamespace(**{**vars(plain), "migration": "spec.json", "migration_sha256": "a" * 64,
                                     "checkpoint_only": True})
        transport.TransportBalanceWtwRun.validate_arguments(migrate)  # the reference family is unchanged
        with self.assertRaisesRegex(ValueError, "no numerical-source migration"):
            wtww.TransportBalanceWtwwRun.validate_arguments(migrate)
        with self.assertRaises(restart.RestartError):
            migration._patch_id_for_profile(wtww.PROFILE)
        with self.assertRaisesRegex(paired.PairedRunError, "replay"):
            wtww.TransportBalanceWtwwRun(None, SimpleNamespace(replay_reference="reference.json"), None, None)


class RestartEnvelopeTests(unittest.TestCase):
    def test_every_prefix_cursor_validates_and_follows_the_four_rows(self):
        sequence = parsed()
        for mode in paired.WIND_SOIL_WATER_POLICIES:
            for purpose in ("production", "qualification"):
                for cursor in range(5):
                    with self.subTest(mode=mode, purpose=purpose, cursor=cursor):
                        value = wtww_envelope(cursor, mode, purpose)
                        self.assertIs(restart.validate_envelope(value), value)
                        self.assertEqual(restart.schedule_events(value), wtww.EVENT_IDS)
                        restart.check_schedule(value, sequence)
                        self.assertEqual([r["event_id"] for r in paired.remaining_events(sequence, cursor)],
                                         list(wtww.EVENT_IDS[cursor:]))
                        self.assertEqual(paired.schedule_fully_accepted(sequence, value["state"]["accepted"]), cursor == 4)
        after_wind2 = wtww_envelope(3)
        self.assertEqual(paired.remaining_events(sequence, after_wind2["next_event_index"]), [FOUR_ROWS[3]])
        value = wtww_envelope(4)
        value["next_event_index"] = 5
        with self.assertRaises(restart.RestartError):
            restart.validate_envelope(value)

    def test_missing_bindings_hybrids_rows_and_sealed_hash_mismatches_are_refused(self):
        def edited(change, cursor=3):
            value = wtww_envelope(cursor)
            change(value)
            return value

        def setup_sequence(seq, sealed):
            def change(v):
                v["setup"]["sequence"] = seq
                if sealed:
                    reseal(v)
            return change

        three = paired.parse_sequence(WTW, "wind", input_schema=paired.SHALLOW_WIND_LOSS_WTW_INPUT_SCHEMA, files=BOTH)
        v2 = paired.parse_sequence(V2, "wind", input_schema=paired.CURRENT_INPUT_SCHEMA, files=BOTH)
        identity_edits = dict(
            no_soil=lambda i: i.pop("soil_policy"),
            other_soil=lambda i: i.update(soil_policy=dict(paired.SHALLOW_SOIL_CONTROLS, bottom_drainage="open")),
            no_purpose=lambda i: i.pop(wtww.PURPOSE_KEY),
            none_purpose=lambda i: i.update({wtww.PURPOSE_KEY: None}),
            other_purpose=lambda i: i.update({wtww.PURPOSE_KEY: "other"}),
            bool_purpose=lambda i: i.update({wtww.PURPOSE_KEY: True}),
            no_policy=lambda i: i.pop("wind_soil_water_policy"),
            no_policy_record=lambda i: i.pop("wind_soil_water_policy_record"),
            policy_hash=lambda i: i.update(wind_soil_water_policy_sha256="0" * 64),
            policy_mode=lambda i: i.update(wind_soil_water_policy="preserve"),
            no_profile=lambda i: i.pop("profile"),
            no_input_schema=lambda i: i.pop("input_schema"),
            no_sequence_schema=lambda i: i.pop("sequence_schema"),
            old_transport_profile=lambda i: i.update(profile=transport.PROFILE),
            old_wind_loss_profile=lambda i: i.update(profile=wind_loss.PROFILE),
            wtw3_input_schema=lambda i: i.update(input_schema=paired.SHALLOW_WIND_LOSS_WTW_INPUT_SCHEMA),
            current_input_schema=lambda i: i.update(input_schema=paired.CURRENT_INPUT_SCHEMA),
            wtw3_sequence_schema=lambda i: i.update(sequence_schema=paired.WTW_SEQUENCE_SCHEMA),
            wrong_sha=lambda i: i.update(sequence_sha256="0" * 64),
            no_sha=lambda i: i.pop("sequence_sha256"))
        cases = {label: (lambda f: lambda v: f(v["identity"]))(f) for label, f in identity_edits.items()}
        cases.update(
            setup_policy=lambda v: v["setup"].update(wind_soil_water_policy="preserve"),
            setup_policy_missing=lambda v: v["setup"].pop("wind_soil_water_policy_sha256"),
            missing_loss=lambda v: v["state"].pop("wind_erosion_loss_m3"),
            negative_loss=lambda v: v["state"].update(wind_erosion_loss_m3=-1.0),
            nonfinite_loss=lambda v: v["state"].update(wind_erosion_loss_m3=float("inf")),
            three_rows_sealed=setup_sequence(three, True),
            v2_rows_sealed=setup_sequence(v2, True),
            v1_rows_sealed=setup_sequence(paired.parse_sequence(V1, "wind"), True),
            fifth_row_sealed=setup_sequence(dict(parsed(), events=FOUR_ROWS + [dict(FOUR_ROWS[3], event_id="water_3")]), True),
            dropped_row_sealed=setup_sequence(dict(parsed(), events=FOUR_ROWS[:3]), True),
            swapped_wind_file_sealed=setup_sequence(dict(parsed(), events=[dict(FOUR_ROWS[0], event_file="wind_2.yaml"),
                FOUR_ROWS[1], dict(FOUR_ROWS[2], event_file="wind_1.yaml"), FOUR_ROWS[3]]), True),
            reusable_wind_file_sealed=setup_sequence(dict(parsed(), events=[dict(FOUR_ROWS[0], event_file="wind.yaml"),
                FOUR_ROWS[1], dict(FOUR_ROWS[2], event_file="wind.yaml"), FOUR_ROWS[3]]), True),
            water_2_typed_wind_sealed=setup_sequence(dict(parsed(), events=FOUR_ROWS[:3] + [dict(FOUR_ROWS[3], event_type="wind")]), True),
            other_rain_unsealed=lambda v: v["setup"]["sequence"].update(water_intensity_mm_h=360.0),
            no_setup_sequence=lambda v: v["setup"].pop("sequence"),
            legacy_epoch=lambda v: v.update(epoch={"kind": "legacy_recovery", "prefix_accounting_complete": False}),
            partial_epoch=lambda v: v.update(epoch={"kind": "original", "prefix_accounting_complete": False}),
            truthy_epoch=lambda v: v.update(epoch={"kind": "original", "prefix_accounting_complete": 1}),
            extra_epoch_key=lambda v: v.update(epoch={"kind": "original", "prefix_accounting_complete": True, "rekeyed": True}))
        for label, change in cases.items():
            with self.subTest(label=label), self.assertRaises(restart.RestartError):
                restart.validate_envelope(edited(change))
        value = wtww_envelope(4, mode="preserve")
        value["state"]["wind_erosion_loss_m3"] = 0.25
        with self.assertRaises(restart.RestartError):
            restart.validate_envelope(value)

    def test_old_three_event_and_historical_records_keep_their_meaning_and_refuse_new_markers(self):
        for cursor in range(4):
            value = prefix_envelope(cursor)
            restart.validate_envelope(value)
            self.assertEqual(restart.schedule_events(value), restart._WTW_EVENTS)
        for cursor in range(5):
            value = legacy_envelope(cursor)
            before = restart.canonical(value)
            restart.validate_envelope(value)
            self.assertEqual(restart.schedule_events(value), restart._EVENTS)
            self.assertEqual(restart.canonical(value), before)
        self.assertNotIn(b"wtww", restart.canonical(legacy_envelope(4)))
        markers = dict(profile=wtww.PROFILE, input_schema=wtww.INPUT_SCHEMA, sequence_schema=wtww.SEQUENCE_SCHEMA)
        for key, mark in markers.items():
            for label, make in (("three_event", prefix_envelope), ("historical", legacy_envelope)):
                value = make(3)
                value["identity"][key] = mark
                with self.subTest(key=key, family=label), self.assertRaises(restart.RestartError):
                    restart.validate_envelope(value)
        for label, make in (("three_event", prefix_envelope), ("historical", legacy_envelope)):
            value = make(3)
            value["setup"]["sequence"]["schema"] = wtww.SEQUENCE_SCHEMA
            with self.subTest(setup=label), self.assertRaises(restart.RestartError):
                restart.validate_envelope(value)
        # A fully marked three-event record never becomes four events by appending a row.
        value = prefix_envelope(3)
        value["setup"]["sequence"]["events"].append(dict(FOUR_ROWS[3]))
        reseal(value)
        with self.assertRaises(restart.RestartError):
            restart.validate_envelope(value)

    def test_check_schedule_refuses_cross_family_sequences_with_equal_event_ids(self):
        sequence = parsed()
        three = paired.parse_sequence(WTW, "wind", input_schema=paired.SHALLOW_WIND_LOSS_WTW_INPUT_SCHEMA, files=BOTH)
        v1 = paired.parse_sequence(V1, "wind")
        v2 = paired.parse_sequence(V2, "wind", input_schema=paired.CURRENT_INPUT_SCHEMA, files=BOTH)
        with self.assertRaisesRegex(restart.RestartError, "different schedule families"):
            restart.check_schedule(legacy_envelope(3), sequence)
        for other in (v1, v2):
            with self.subTest(other=other.get("schema")), self.assertRaisesRegex(restart.RestartError, "different schedule families"):
                restart.check_schedule(wtww_envelope(3), other)
        with self.assertRaisesRegex(restart.RestartError, "different schedules"):
            restart.check_schedule(prefix_envelope(3), sequence)
        with self.assertRaisesRegex(restart.RestartError, "different schedules"):
            restart.check_schedule(wtww_envelope(3), three)
        # The reference pairings are unchanged.
        restart.check_schedule(legacy_envelope(3), v1)
        restart.check_schedule(prefix_envelope(3), three)

    def test_three_event_prefix_scalars_are_carried_without_claiming_a_fourth_event(self):
        """Scalar metadata only: the explicit native rekey and cold restore are root's separate gates."""
        old = prefix_envelope(3)
        old["state"]["wind_erosion_loss_m3"] = .1 + .2
        winds = receipts_for(old, "remove_net_erosion")
        new = wtww_envelope(3)
        new["state"] = copy.deepcopy(old["state"])
        for value in (old, new):
            restart.validate_envelope(value)
            self.assertEqual(restart.audit_wind_erosion_loss(dict(wind_erosion_loss_m3=.1 + .2), "remove_net_erosion",
                                                             winds, value["state"]["accepted"]), .1 + .2)
        self.assertEqual(restart.canonical(old["state"]), restart.canonical(new["state"]))
        self.assertEqual(old["head"], new["head"])
        self.assertEqual([r["event_id"] for r in new["state"]["accepted"]], list(wtww.PREFIX_EVENT_IDS))
        self.assertNotEqual(restart.canonical(old["identity"]), restart.canonical(new["identity"]))
        self.assertEqual(restart.schedule_events(old), wtww.PREFIX_EVENT_IDS)  # the old record stays three-event
        with self.assertRaises(restart.RestartError):
            restart.check_schedule(old, parsed())
        restart.check_schedule(new, parsed())
        self.assertEqual([r["event_id"] for r in paired.remaining_events(parsed(), new["next_event_index"])], ["water_2"])
        self.assertFalse(paired.schedule_fully_accepted(parsed(), new["state"]["accepted"]))

    def test_published_record_roundtrip_keeps_receipts_and_loss_and_refuses_rebinding(self):
        value = wtww_envelope(3)
        value["state"]["wind_erosion_loss_m3"] = .1 + .2
        winds = receipts_for(value, "remove_net_erosion")
        receipts = dict(schema=restart.RECEIPTS_SCHEMA, occurrences=[], winds=winds, closures=[], closure_history=[])
        with TemporaryDirectory() as tmp:
            store = Path(tmp).resolve()
            value["receipts"]["sha256"] = restart.publish_record(store / value["receipts"]["file"], receipts)["sha256"]
            ref = restart.publish_record(store / "after_03_wind_2.json", value)
            loaded, got, _native = restart.read_restart(ref["path"], ref["sha256"], expected_identity=value["identity"])
            self.assertEqual(restart.canonical(loaded), restart.canonical(value))
            self.assertEqual(loaded["state"]["wind_erosion_loss_m3"].hex(), (.1 + .2).hex())
            self.assertEqual(got["winds"], winds)
            restart.check_schedule(loaded, parsed())
            old = prefix_envelope(3)["identity"]
            for label, other in dict(three_event_identity=old,
                                     qualification=dict(value["identity"], **{wtww.PURPOSE_KEY: "qualification"}),
                                     preserve=dict(value["identity"], **policy_fields("preserve")),
                                     other_rain=dict(value["identity"], sequence_sha256=restart.digest(restart.canonical(
                                         dict(parsed(), water_intensity_mm_h=360.0))))).items():
                with self.subTest(label=label), self.assertRaisesRegex(restart.RestartError, "identity differ"):
                    restart.read_restart(ref["path"], ref["sha256"], expected_identity=other)
            bad = restart.publish_record(store / "bad.receipts.json", dict(receipts, winds=winds[:1]))
            value["receipts"] = dict(file="bad.receipts.json", sha256=bad["sha256"])
            bad_ref = restart.publish_record(store / "bad.json", value)
            with self.assertRaises(restart.RestartError):
                restart.read_restart(bad_ref["path"], bad_ref["sha256"])

    def test_wrapper_save_read_install_keep_the_loss_key_with_mocked_native_calls(self):
        """Explicit mocks of the native checkpoint module; no native save, load or qualification occurs."""
        import maple_syrup
        for cursor, label in ((3, "after_03_wind_2"), (4, "after_04_water_2")):
            with self.subTest(cursor=cursor):
                value = wtww_envelope(cursor)
                winds = receipts_for(value, "remove_net_erosion")
                total = .1 + .2
                Boundary = type("Boundary", (), {})
                head = Boundary(); head.role = "boundary"; head.t_s = float.fromhex(value["head"]["time_s_hex"])
                head.routing = (SimpleNamespace(topology_sha256=value["head"]["topology_sha256"]),)
                head.ledger = dict(rain_m3=1., drainage_m3=.25, outlet_export_m3=.5, n_occurrences=1, wind_erosion_loss_m3=total)
                context = SimpleNamespace(record=lambda: dict(soil_water_policy="remove_net_erosion"))
                native = ModuleType("maple_syrup.floating_boundary_checkpoint_cuda")
                native.save_accepted_boundary_checkpoint_cuda = Mock(return_value=dict(manifest_sha256="b" * 64))
                loaded = SimpleNamespace(lineage=SimpleNamespace(head=head), head=head, wind_context=context)
                native.load_accepted_boundary_checkpoint_cuda = Mock(return_value=loaded)
                with TemporaryDirectory() as tmp, patch.object(maple_syrup, "floating_boundary_checkpoint_cuda", native, create=True):
                    root = Path(tmp)
                    run = SimpleNamespace(**{key: copy.deepcopy(value["state"][key]) for key in restart._STATE_KEYS})
                    run.counters["movie_frames"] = 0
                    run.lineage, run.wind_context, run.winds = SimpleNamespace(head=head), context, winds
                    run.occurrences, run.closures, run.closure_history = [], [], []
                    run.restart_identity, run.out = value["identity"], root / "output"
                    run.checkpoint_factory, run.original_topology, run.terrain_source = object(), object(), object()
                    run.quota = lambda: {}
                    before = dict(head.ledger)
                    ref = restart.save_restart(run, root / "checkpoints", next_event_index=cursor,
                                               initial_inventory=[5.], setup=value["setup"])
                    self.assertEqual(Path(ref["path"]).name, label + ".json")
                    saved, got, child = restart.read_restart(ref["path"], ref["sha256"], expected_identity=run.restart_identity)
                    self.assertEqual(saved["state"]["wind_erosion_loss_m3"].hex(), total.hex())
                    self.assertEqual(restart.schedule_events(saved), wtww.EVENT_IDS)

                    def fresh(identity=run.restart_identity):
                        return SimpleNamespace(restart_identity=identity, checkpoint_factory=object(),
                            original_topology=run.original_topology, context=object(), terrain_source=run.terrain_source,
                            policy=SimpleNamespace(device_id=0), quota=lambda: {}, check_boundary=Mock(),
                            footprint_of=Mock(return_value=(0, 0)))
                    restored = fresh()
                    restart.restore_restart(restored, saved, got, child)
                    self.assertEqual(restored.winds, winds)
                    self.assertEqual([r["event_id"] for r in restored.accepted], list(wtww.EVENT_IDS[:cursor]))
                    self.assertEqual(head.ledger, before, "scalar restore must never apply the physical loss again")
                    with self.assertRaisesRegex(restart.RestartError, "identity differs"):
                        restart.restore_restart(fresh(prefix_envelope(3)["identity"]), saved, got, child)
                    head.ledger["wind_erosion_loss_m3"] = .7
                    with self.assertRaises(restart.RestartError):
                        restart.restore_restart(fresh(), saved, got, child)


class CoordinatorSourceTests(unittest.TestCase):
    def test_prepare_admits_the_explicit_wind_files_and_setup_policy_binding(self):
        prepare = inspect.getsource(paired._prepare)
        self.assertIn("(PER_EVENT_SEQUENCE_SCHEMA, WTW_SEQUENCE_SCHEMA, WTWW_SEQUENCE_SCHEMA)", prepare)
        self.assertIn('manifest["schema"] in (SHALLOW_WIND_LOSS_WTW_INPUT_SCHEMA, SHALLOW_WIND_LOSS_WTWW_INPUT_SCHEMA)', prepare)
        self.assertIn('del setup["wind_file"]', prepare)
        # The three-event identity branch and the subclass identity hook are unchanged.
        self.assertIn('if run.sequence.get("schema") == WTW_SEQUENCE_SCHEMA:', prepare)
        self.assertIn("run.restart_identity.update(extra_identity())", prepare)
        self.assertLess(prepare.index("check_schedule(envelope, run.sequence)"), prepare.index("restore_restart(run, envelope"))
        execute = inspect.getsource(paired._execute)
        self.assertIn("schedule_fully_accepted(run.sequence, run.accepted)", execute)
        self.assertNotIn("water_2", execute)


if __name__ == "__main__":
    unittest.main()
