"""The three-event wind-water-wind profile is explicit, separate and never a cut-down four-event run.

Source and metadata checks only: parsing, input admission, native occurrence
parsing of the declared wind records, schedule completion, the scalar restart
envelope and the unchanged soil-depth guard. Nothing here runs transport, water,
a GPU or a saved model state, and no scientific claim is made.
"""
from fractions import Fraction
import hashlib
import inspect
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

from masy import paired_current_runner as current
from masy import paired_restart as restart
from masy import paired_terrain_runner as runner
from masy import paired_wtw_runner as wtw
from masy.paired_terrain_runner import PairedRunError, parse_sequence

CONTROLS = (b'# water_duration_s=600\n# water_intensity_mm_h=1080\n'
            b'# event_chunk_s=1\n# max_event_calls=7200\n# max_recession_occurrences=16\n'
            b'# water_movie_interval_s=10\n# recession_movie_interval_s=60\n'
            b'event_id,event_type,event_file\n')
ROW1, ROW2, ROW3 = b'wind_1,wind,wind_1.yaml\n', b'water_1,water,\n', b'wind_2,wind,wind_2.yaml\n'
WTW = b'# schema=masy.bare_wind_water_wind_sequence.v1\n' + CONTROLS + ROW1 + ROW2 + ROW3
V1 = (b'# schema=masy.paired_bare_sequence.v1\n' + CONTROLS +
      b'wind_1,wind,wind.yaml\nwater_1,water,\nwind_2,wind,wind.yaml\nwater_2,water,\n')
V2 = b'# schema=masy.paired_bare_sequence.v2\n' + CONTROLS + ROW1 + ROW2 + ROW3 + b'water_2,water,\n'
BOTH = {"wind_1.yaml": "1" * 64, "wind_2.yaml": "2" * 64}
CONTROL_VALUES = dict(water_duration_s=600.0, water_intensity_mm_h=1080.0, event_chunk_s=1.0, water_movie_interval_s=10.0,
                      recession_movie_interval_s=60.0, max_event_calls=7200, max_recession_occurrences=16)
FOUR = [dict(event_id="wind_1", event_type="wind", event_file="wind.yaml"),
        dict(event_id="water_1", event_type="water", event_file=""),
        dict(event_id="wind_2", event_type="wind", event_file="wind.yaml"),
        dict(event_id="water_2", event_type="water", event_file="")]
THREE = [dict(event_id="wind_1", event_type="wind", event_file="wind_1.yaml"),
         dict(event_id="water_1", event_type="water", event_file=""),
         dict(event_id="wind_2", event_type="wind", event_file="wind_2.yaml")]


def wind_yaml(direction):
    """Twenty-four 300 s blocks at u* = 0.8 m/s in one native downwind direction."""
    return ('wind_forcing:\n  blocks:\n' + ''.join(
        f'  - shear_velocity_m_s: 0.8\n    direction_deg: {direction}\n    duration_s: 300\n' for _ in range(24))).encode()


FIRST, SECOND = wind_yaml("90"), wind_yaml("270")


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def write_inputs(root, *, schema=runner.WTW_INPUT_SCHEMA, scenario=WTW, names=None, kind="wind", hydraulics=None,
                 bodies=None):
    """A real manifest over real wind/sequence bytes; soil, plane and case bodies are labelled placeholders."""
    root = Path(root).resolve()
    names = runner.WTW_REQUIRED_FILES if names is None else names
    content = {name: b"labelled validator fixture\n" for name in (*names, "case/case.yaml")}
    content.update({k: v for k, v in {"scenario.csv": scenario, "wind_1.yaml": FIRST, "wind_2.yaml": SECOND,
                                      **(bodies or {})}.items() if k in content})
    files = {}
    for name, body in content.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(body)
        files[name] = sha(body)
    controls = {"friction_factor": 5.0, "hydraulics": hydraulics or {"kind": "local_inertial"}}
    raw = json.dumps({"schema": schema, "controls": controls, "files": files, "scenario_kind": kind,
                      "genesis": {"directory": str(root), "manifest_sha256": "a" * 64}}).encode()
    (root / "input_manifest.json").write_bytes(raw)
    return root, sha(raw)


def parsed_wtw():
    return parse_sequence(WTW, "wind", input_schema=runner.WTW_INPUT_SCHEMA, files=BOTH)


INTERVALS = ((0.0, 7200.0), (7200.0, 9923.5), (9923.5, 17123.5), (17123.5, 19000.25))


def accepted_rows(rows):
    return [dict(event_id=k, event_type=t, clocks=runner._clock(*INTERVALS[i])) for i, (k, t) in enumerate(rows)]


def envelope(cursor, *, sequence, identity, rows):
    return dict(schema=restart.SCHEMA, identity=identity,
        native=dict(directory=f"after_{cursor:02d}.native", manifest_sha256="b" * 64),
        receipts=dict(file=f"after_{cursor:02d}.receipts.json", sha256="c" * 64), next_event_index=cursor,
        head=dict(role="boundary", time_s_hex=(INTERVALS[cursor - 1][1] if cursor else 0.0).hex(), topology_sha256="d" * 64),
        state=dict(accepted=accepted_rows(rows[:cursor]), counters={"water_occurrences": int(cursor >= 2)},
            rain_m3=1.0, drainage_m3=0.25, export_m3=0.5, water_export_exact=Fraction(1, 2),
            sediment_export_exact=[Fraction(1, 7)], wind_export_exact=[Fraction(0)], wind_input_exact=[Fraction(0)]),
        setup={"sequence": sequence}, initial_inventory_hex=[(5.0).hex()],
        epoch={"kind": "original", "prefix_accounting_complete": True}, outputs={}, parent_envelope_sha256=None)


def wtw_identity(sequence=None):
    sequence = parsed_wtw() if sequence is None else sequence
    return dict(schema="masy.paired_restart_identity.v1", source_lock_sha256="e" * 64, input_manifest_sha256="f" * 64,
                genesis_manifest_sha256="a" * 64, sequence_sha256=restart.digest(restart.canonical(sequence)),
                profile=wtw.PROFILE, input_schema=wtw.INPUT_SCHEMA, sequence_schema=wtw.SEQUENCE_SCHEMA)


def wtw_envelope(cursor=3):
    sequence = parsed_wtw()
    return envelope(cursor, sequence=sequence, identity=wtw_identity(sequence), rows=runner.WTW_EVENT_ROWS)


def legacy_envelope(cursor=4):
    sequence = parse_sequence(V1, "wind")
    identity = dict(schema="masy.paired_restart_identity.v1", source_lock_sha256="e" * 64,
                    sequence_sha256=restart.digest(restart.canonical(sequence)))
    return envelope(cursor, sequence=sequence, identity=identity, rows=runner.EVENT_ROWS)


class LegacyUnchangedTests(unittest.TestCase):
    def test_historical_constants_and_results_are_exactly_four_events(self):
        self.assertEqual(runner.INPUT_SCHEMA, "masy.paired_bare_inputs.v1")
        self.assertEqual(runner.CURRENT_INPUT_SCHEMA, "masy.paired_bare_inputs.v2")
        self.assertEqual(runner.SEQUENCE_SCHEMA, "masy.paired_bare_sequence.v1")
        self.assertEqual(runner.PER_EVENT_SEQUENCE_SCHEMA, "masy.paired_bare_sequence.v2")
        self.assertEqual(runner.EVENT_ROWS, (("wind_1", "wind"), ("water_1", "water"), ("wind_2", "wind"),
                                             ("water_2", "water")))
        self.assertEqual(restart._EVENTS, ("wind_1", "water_1", "wind_2", "water_2"))
        self.assertEqual(restart.SCHEMA, "masy.paired_accepted_restart.v1")
        v1 = parse_sequence(V1, "wind")
        self.assertEqual(v1, dict(CONTROL_VALUES, events=FOUR))
        self.assertNotIn("schema", v1)
        v2 = parse_sequence(V2, "wind", input_schema=runner.CURRENT_INPUT_SCHEMA, files=BOTH)
        self.assertEqual(v2, dict(CONTROL_VALUES, events=THREE + [FOUR[3]], schema="masy.paired_bare_sequence.v2"))

    def test_historical_sequences_cannot_drop_their_fourth_event(self):
        with self.assertRaises(PairedRunError):
            parse_sequence(V1.replace(b'water_2,water,\n', b''), "wind")
        with self.assertRaises(PairedRunError):
            parse_sequence(V2.replace(b'water_2,water,\n', b''), "wind", input_schema=runner.CURRENT_INPUT_SCHEMA, files=BOTH)
        for raw in (V1, V2):  # and neither is admitted under the three-event input schema
            with self.assertRaises(PairedRunError):
                parse_sequence(raw, "wind", input_schema=runner.WTW_INPUT_SCHEMA, files=BOTH)

    def test_default_validator_and_profiles_are_not_the_three_event_family(self):
        self.assertEqual(inspect.signature(runner.validate_inputs).parameters["schema"].default, runner.INPUT_SCHEMA)
        self.assertEqual(runner._Run.profile, "masy.paired_terrain_runner.cuda.v1")
        self.assertEqual(current.CurrentRun.profile, "masy.paired_terrain_runner.current_20261203.cuda.v1")
        self.assertEqual(current.INPUT_SCHEMA, runner.CURRENT_INPUT_SCHEMA)
        self.assertEqual(runner._Run.profile_record(None), {})
        self.assertIs(current.CurrentRun.profile_record, runner._Run.profile_record)


class SequenceTests(unittest.TestCase):
    def parse(self, raw=WTW, kind="wind", schema=runner.WTW_INPUT_SCHEMA, files=BOTH):
        return parse_sequence(raw, kind, input_schema=schema, files=files)

    def test_exact_three_rows_with_the_existing_controls(self):
        got = self.parse()
        self.assertEqual(got, dict(CONTROL_VALUES, events=THREE, schema="masy.bare_wind_water_wind_sequence.v1"))
        self.assertEqual(got["schema"], wtw.SEQUENCE_SCHEMA)
        self.assertEqual(tuple(e["event_id"] for e in got["events"]), wtw.EVENT_IDS)
        self.assertEqual((got["water_duration_s"], got["water_intensity_mm_h"]), (600.0, 1080.0))
        with self.assertRaises(PairedRunError):  # still no calendar or undeclared control
            self.parse(WTW.replace(b'# event_chunk_s=1', b'# start_date=2026-01-01\n# event_chunk_s=1'))

    def test_wrong_extra_and_fourth_rows_are_refused(self):
        edits = ((ROW3, ROW3 + b'water_2,water,\n'), (ROW3, ROW3 + b'water_2,water,wind_2.yaml\n'),
                 (ROW3, ROW3 + b'wind_3,wind,wind_2.yaml\n'), (ROW3, ROW3 + b'null_4,water,\n'),
                 (ROW3, ROW3 + ROW3), (ROW3, b''), (ROW2, b''), (ROW1, b''),
                 (ROW1, b'wind_1,wind,wind_2.yaml\n'), (ROW3, b'wind_2,wind,wind_1.yaml\n'),
                 (ROW1, b'wind_1,wind,wind.yaml\n'), (ROW3, b'wind_2,wind,null.yaml\n'), (ROW3, b'wind_2,wind,\n'),
                 (ROW3, b'wind_2,water,\n'), (ROW2, b'water_1,water,wind_2.yaml\n'), (ROW2, b'water_1,wind,wind_1.yaml\n'),
                 (ROW3, b'wind_2,wind,./wind_2.yaml\n'), (ROW3, b'wind_2,wind,case/wind_2.yaml\n'),
                 (ROW3, b'wind_2,wind,wind_2.yaml,\n'), (ROW3, b'wind_2,wind,wind_2.yaml'),
                 (b'sequence.v1\n', b'sequence.v2\n'), (b'sequence.v1\n', b'sequence.v1 \n'))
        for old, new in edits:
            self.assertIn(old, WTW)
            with self.subTest(new=new), self.assertRaises(PairedRunError):
                self.parse(WTW.replace(old, new, 1))
        with self.assertRaises(PairedRunError):  # the two winds exchanged
            self.parse(WTW.replace(ROW1, b'X').replace(ROW3, ROW1).replace(b'X', ROW3))
        with self.assertRaises(PairedRunError):  # wind, wind, water is another experiment
            self.parse(WTW.replace(ROW2 + ROW3, ROW3 + ROW2))

    def test_schema_confusion_is_refused_in_both_directions(self):
        with self.assertRaises(PairedRunError):
            parse_sequence(WTW, "wind")  # the old two-argument call never admits it
        for schema in (runner.INPUT_SCHEMA, runner.CURRENT_INPUT_SCHEMA, None, "masy.paired_bare_inputs.wtw.v2"):
            with self.subTest(schema=schema), self.assertRaises(PairedRunError):
                self.parse(schema=schema)
        four_under_wtw_name = WTW.replace(ROW3, ROW3 + b'water_2,water,\n')
        for schema in (runner.CURRENT_INPUT_SCHEMA, runner.WTW_INPUT_SCHEMA):
            with self.subTest(four=schema), self.assertRaises(PairedRunError):
                self.parse(four_under_wtw_name, schema=schema)

    def test_both_wind_records_and_the_wind_scenario_are_required(self):
        for files in (None, {}, {"wind_1.yaml": "1" * 64}, {"wind_2.yaml": "2" * 64},
                      {**BOTH, "wind.yaml": "3" * 64}, {**BOTH, "null.yaml": "3" * 64}):
            with self.subTest(files=files), self.assertRaises(PairedRunError):
                self.parse(files=files)
        with self.assertRaises(PairedRunError):
            self.parse(kind="null")


class InputAdmissionTests(unittest.TestCase):
    def test_wtw_manifest_is_admitted_only_under_its_own_schema(self):
        with tempfile.TemporaryDirectory() as tmp:
            root, digest = write_inputs(tmp)
            _root, record, _sha = runner.validate_inputs(root, digest, schema=runner.WTW_INPUT_SCHEMA)
            self.assertEqual(record["schema"], "masy.paired_bare_inputs.wtw.v1")
            self.assertEqual((record["files"]["wind_1.yaml"], record["files"]["wind_2.yaml"]), (sha(FIRST), sha(SECOND)))
            self.assertNotIn("wind.yaml", record["files"])
            self.assertNotIn("null.yaml", record["files"])
            for schema in (runner.INPUT_SCHEMA, runner.CURRENT_INPUT_SCHEMA):
                with self.subTest(schema=schema), self.assertRaises(PairedRunError):
                    runner.validate_inputs(root, digest, schema=schema)
            with self.assertRaises(PairedRunError):
                runner.validate_inputs(root, digest)  # the unchanged default is still inputs.v1
            with self.assertRaises(PairedRunError):
                current.validate_inputs(root, digest)

    def test_wtw_schema_refuses_four_event_and_legacy_shaped_inputs(self):
        cases = dict(
            four_event_v2=dict(scenario=V2),
            four_event_v1=dict(scenario=V1),
            fourth_row=dict(scenario=WTW.replace(ROW3, ROW3 + b'water_2,water,\n')),
            placeholder_sequence=dict(scenario=b"labelled validator fixture\n"),
            null_scenario=dict(kind="null"),
            reusable_wind_declared=dict(names=(*runner.WTW_REQUIRED_FILES, "wind.yaml")),
            null_declared=dict(names=(*runner.WTW_REQUIRED_FILES, "null.yaml")),
            third_wind=dict(names=(*runner.WTW_REQUIRED_FILES, "wind_3.yaml")),
            missing_second=dict(names=tuple(n for n in runner.WTW_REQUIRED_FILES if n != "wind_2.yaml")),
            missing_first=dict(names=tuple(n for n in runner.WTW_REQUIRED_FILES if n != "wind_1.yaml")),
            legacy_required_set=dict(names=runner.REQUIRED_FILES))
        for label, kwargs in cases.items():
            with self.subTest(label=label), tempfile.TemporaryDirectory() as tmp:
                root, digest = write_inputs(tmp, **kwargs)
                with self.assertRaises(PairedRunError):
                    runner.validate_inputs(root, digest, schema=runner.WTW_INPUT_SCHEMA)

    def test_current_schema_does_not_admit_the_three_event_sequence(self):
        with tempfile.TemporaryDirectory() as tmp:
            names = (*runner.REQUIRED_FILES, *runner.EVENT_WIND_FILES)
            root, digest = write_inputs(tmp, schema=runner.CURRENT_INPUT_SCHEMA, names=names)
            with self.assertRaises(PairedRunError):
                runner.validate_inputs(root, digest, schema=runner.CURRENT_INPUT_SCHEMA)

    def test_changed_or_exchanged_wind_bytes_are_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            root, digest = write_inputs(tmp)
            (root / "wind_2.yaml").write_bytes(FIRST)
            with self.assertRaisesRegex(PairedRunError, "wind_2.yaml"):
                runner.validate_inputs(root, digest, schema=runner.WTW_INPUT_SCHEMA)

    def test_profile_validator_checks_hydraulics_before_any_native_import(self):
        with tempfile.TemporaryDirectory() as tmp:
            root, digest = write_inputs(tmp, hydraulics={"kind": "method5"})
            with self.assertRaisesRegex(PairedRunError, "per-face exterior elevations"):
                wtw.validate_inputs(root, digest)


class OccurrenceTests(unittest.TestCase):
    def test_both_declared_records_are_distinct_native_occurrences(self):
        from masy.sequential_terrain_cuda import SequentialWindOccurrence
        with tempfile.TemporaryDirectory() as tmp:
            root, digest = write_inputs(Path(tmp) / "inputs")
            selected = runner.validate_inputs(root, digest, schema=runner.WTW_INPUT_SCHEMA)
            frozen, record, _sha = runner.freeze_inputs(selected, Path(tmp) / "frozen",
                validator=lambda r, s: runner.validate_inputs(r, s, schema=runner.WTW_INPUT_SCHEMA))
            sequence = parse_sequence((frozen / "scenario.csv").read_bytes(), record["scenario_kind"],
                                      input_schema=record["schema"], files=record["files"])
            got = runner.prepare_wind_occurrences(frozen, sequence, record["files"], SequentialWindOccurrence.read)
            self.assertEqual(list(got), ["wind_1", "wind_2"])
            first, second = got["wind_1"], got["wind_2"]
            # Native parsed forcing: opposite directions, the same two hours of 24 x 300 s at u* 0.8.
            self.assertEqual([float(b.direction_deg) for b in first.blocks], [90.0] * 24)
            self.assertEqual([float(b.direction_deg) for b in second.blocks], [270.0] * 24)
            for occ in (first, second):
                self.assertIs(type(occ), SequentialWindOccurrence)
                self.assertEqual([float(b.duration_s) for b in occ.blocks], [300.0] * 24)
                self.assertTrue(all(float(b.shear_velocity_m_s) == 0.8 for b in occ.blocks))
                self.assertEqual(occ.declared_duration_s, 7200.0)
            self.assertEqual((first.index, first.occurrence_id, first.reference, first.sha256),
                             (0, "wind_1", "wind_1.yaml", sha(FIRST)))
            self.assertEqual((second.index, second.occurrence_id, second.reference, second.sha256),
                             (1, "wind_2", "wind_2.yaml", sha(SECOND)))
            self.assertNotEqual(first.sha256, second.sha256)
            self.assertNotEqual(first.occurrence_sha256, second.occurrence_sha256)
            for event_id, index, name in (("wind_1", 0, "wind_1.yaml"), ("wind_2", 1, "wind_2.yaml")):
                direct = SequentialWindOccurrence.read(frozen / name, index=index, occurrence_id=event_id)
                self.assertEqual(got[event_id].record(), direct.record())
            records = runner.wind_event_records(got, 100.0)
            self.assertEqual([(r["event_id"], r["event_file"], r["file_sha256"], r["declared_duration_s"], r["blocks"])
                              for r in records],
                             [("wind_1", "wind_1.yaml", sha(FIRST), 7200.0, 24), ("wind_2", "wind_2.yaml", sha(SECOND), 7200.0, 24)])
            self.assertEqual(runner.wind_accounting_step_bound(got.values(), 100.0), 24 * 4)
            # A manifest whose hashes are exchanged is not accepted for the other file.
            exchanged = {**record["files"], "wind_1.yaml": sha(SECOND), "wind_2.yaml": sha(FIRST)}
            with self.assertRaises(PairedRunError):
                runner.prepare_wind_occurrences(frozen, sequence, exchanged, SequentialWindOccurrence.read)


class ScheduleCompletionTests(unittest.TestCase):
    def test_completion_is_the_exact_declared_schedule_not_a_count_or_prefix(self):
        three, four = parsed_wtw(), parse_sequence(V1, "wind")
        rows3, rows4 = accepted_rows(runner.WTW_EVENT_ROWS), accepted_rows(runner.EVENT_ROWS)
        self.assertTrue(runner.schedule_fully_accepted(three, rows3))
        self.assertTrue(runner.schedule_fully_accepted(four, rows4))
        self.assertFalse(runner.schedule_fully_accepted(four, rows3))   # a four-event run stopped after wind_2
        self.assertFalse(runner.schedule_fully_accepted(three, rows4))  # a fourth event in a three-event run
        for partial in (rows3[:2], rows3[:1], [], rows3[1:], [rows3[0], rows3[2], rows3[1]],
                        [rows3[0], rows3[1], dict(rows3[2], event_type="water")],
                        [rows3[0], rows3[1], dict(rows3[2], event_id="water_2")]):
            self.assertFalse(runner.schedule_fully_accepted(three, partial))
        self.assertFalse(runner.schedule_fully_accepted(dict(three, events=[]), []))

    def test_remaining_rows_follow_the_cursor_inside_the_declared_schedule(self):
        three, four = parsed_wtw(), parse_sequence(V1, "wind")
        self.assertEqual([r["event_id"] for r in runner.remaining_events(three, 0)], ["wind_1", "water_1", "wind_2"])
        self.assertEqual(runner.remaining_events(three, 2), [THREE[2]])  # after water_1: only wind_2
        self.assertEqual(runner.remaining_events(three, 3), [])          # terminal: nothing is appended
        self.assertEqual([r["event_id"] for r in runner.remaining_events(four, 3)], ["water_2"])
        self.assertEqual(runner.remaining_events(four, 4), [])
        for sequence, cursor in ((three, 4), (three, -1), (four, 5), (three, True), (three, 2.0), (three, None)):
            with self.subTest(cursor=cursor), self.assertRaises(PairedRunError):
                runner.remaining_events(sequence, cursor)

    def test_the_coordinator_uses_the_resolved_schedule(self):
        source = inspect.getsource(runner._execute)
        self.assertIn("schedule_fully_accepted(run.sequence, run.accepted)", source)
        self.assertIn("remaining_events(run.sequence, run.next_event_index)", source)
        self.assertNotIn("len(run.accepted) != 4", source)
        self.assertNotIn("water_2", source)
        # Completion is written only after the schedule check and the history close.
        self.assertLess(source.index("schedule_fully_accepted"), source.index("physical_complete=True"))
        self.assertLess(source.index("physical_complete=True"), source.index('result["complete"] = '))

    def test_terminal_wind_is_closed_by_the_inherited_native_path(self):
        self.assertIs(wtw.WtwRun.wind_event, runner._Run.wind_event)
        self.assertIs(wtw.WtwRun.storm, runner._Run.storm)
        self.assertIs(wtw.WtwRun.recession, runner._Run.recession)
        source = inspect.getsource(runner._Run.wind_event)
        for step in ("execute_finalized", "stage_wind_handoff", "adopt_wind_handoff",
                     'self.recession(event_id, "wind_handoff_surface_return")'):
            self.assertIn(step, source)
        self.assertLess(source.index("adopt_wind_handoff"), source.index("wind_handoff_surface_return"))


class ProfileTests(unittest.TestCase):
    def test_profile_is_separate_and_reuses_the_current_adapters(self):
        self.assertEqual(wtw.PROFILE, "masy.paired_wtw_runner.cuda.v1")
        self.assertEqual(wtw.INPUT_SCHEMA, "masy.paired_bare_inputs.wtw.v1")
        self.assertEqual(wtw.SEQUENCE_SCHEMA, "masy.bare_wind_water_wind_sequence.v1")
        self.assertEqual(wtw.EVENT_IDS, ("wind_1", "water_1", "wind_2"))
        self.assertNotIn(wtw.PROFILE, (runner.PROFILE, current.PROFILE))
        self.assertTrue(issubclass(wtw.WtwRun, current.CurrentRun))
        self.assertIs(wtw.WtwRun.hydraulic_control, current.CurrentRun.hydraulic_control)
        self.assertIs(wtw.WtwRun.wind_api, current.wind_api)
        self.assertIs(wtw.WtwRun.validate_inputs, wtw.validate_inputs)
        self.assertEqual((restart.WTW_PROFILE, restart.WTW_INPUT_SCHEMA, restart.WTW_SEQUENCE_SCHEMA),
                         (wtw.PROFILE, wtw.INPUT_SCHEMA, wtw.SEQUENCE_SCHEMA))
        with self.assertRaisesRegex(ValueError, "genuine cold terrain runtime"):
            wtw.main([], runtime=object())

    def test_profile_record_names_the_resolved_three_events_or_refuses(self):
        run = wtw.WtwRun.__new__(wtw.WtwRun)
        run.sequence = parsed_wtw()
        record = run.profile_record()
        self.assertEqual(record["declared_event_ids"], ["wind_1", "water_1", "wind_2"])
        self.assertEqual((record["declared_event_count"], record["terminal_event_id"]), (3, "wind_2"))
        self.assertEqual((record["input_schema"], record["sequence_schema"]), (wtw.INPUT_SCHEMA, wtw.SEQUENCE_SCHEMA))
        self.assertEqual(set(record["profile_sources"]),
                         {"paired_wtw_runner.py", "paired_current_runner.py", "paired_restart.py"})
        self.assertEqual(record["profile_sources"]["paired_wtw_runner.py"], sha(Path(wtw.__file__).read_bytes()))
        json.dumps(record, allow_nan=False)
        for other in (parse_sequence(V1, "wind"), parse_sequence(V2, "wind", input_schema=runner.CURRENT_INPUT_SCHEMA, files=BOTH),
                      dict(parsed_wtw(), events=THREE + [FOUR[3]]), None):
            run.sequence = other
            with self.assertRaises(PairedRunError):
                run.profile_record()

    def test_replay_reference_has_no_three_event_form(self):
        with self.assertRaises(PairedRunError):
            wtw.WtwRun(None, SimpleNamespace(replay_reference="reference.json"), None, None)


class SoilGuardTests(unittest.TestCase):
    def test_default_hook_still_refuses_any_shallow_active_cell(self):
        import numpy as np
        hook = runner._Run.validate_initial_soil_depth
        mask = np.array([[True, True], [False, True]])
        hook(None, SimpleNamespace(depth_m=np.array([0.3, 0.3, 0.0, 0.45])), mask)  # inactive cells are not judged
        for depth in ([0.05, 0.05, 0.05, 0.05], [0.3, 0.3, 0.3, 0.05], [0.3, 0.2999999, 0.0, 0.3]):
            with self.subTest(depth=depth), self.assertRaisesRegex(PairedRunError, "full modeled soil depth"):
                hook(None, SimpleNamespace(depth_m=np.array(depth)), mask)

    def test_no_profile_overrides_or_bypasses_the_guard(self):
        self.assertIs(wtw.WtwRun.validate_initial_soil_depth, runner._Run.validate_initial_soil_depth)
        self.assertIs(current.CurrentRun.validate_initial_soil_depth, runner._Run.validate_initial_soil_depth)
        self.assertIs(wtw.WtwRun.water, runner._Run.water)
        self.assertNotIn("validate_initial_soil_depth", vars(wtw.WtwRun))
        self.assertEqual(set(vars(wtw.WtwRun)) - {"__module__", "__doc__", "__qualname__", "__firstlineno__",
                                                   "__static_attributes__"},
                         {"profile", "validate_inputs", "__init__", "profile_record"})
        prepare = inspect.getsource(runner._prepare)
        self.assertIn("run.validate_initial_soil_depth(owner, mask)", prepare)
        self.assertIn("layer_thickness_m=(0.1, 0.1, 0.1)", inspect.getsource(runner.native_soil_config))
        # Historical profiles retain the same guard before every native occurrence.
        water = inspect.getsource(runner._Run.water)
        self.assertIn("self.validate_water_soil_depth(depth)", water)
        self.assertIs(wtw.WtwRun.validate_water_soil_depth, runner._Run.validate_water_soil_depth)
        self.assertIs(current.CurrentRun.validate_water_soil_depth, runner._Run.validate_water_soil_depth)
        import numpy as np
        run = object.__new__(wtw.WtwRun)
        run.mask = np.array([[True, True]])
        with self.assertRaisesRegex(PairedRunError, "soil became shallower"):
            run.validate_water_soil_depth(np.array([0.3, 0.05]))


class RestartEnvelopeTests(unittest.TestCase):
    def test_three_event_cursor_is_bounded_zero_to_three(self):
        for cursor in range(4):
            with self.subTest(cursor=cursor):
                value = wtw_envelope(cursor)
                self.assertIs(restart.validate_envelope(value), value)
                self.assertEqual(restart.schedule_events(value), ("wind_1", "water_1", "wind_2"))
        value = wtw_envelope(3)
        value["next_event_index"] = 4
        with self.assertRaisesRegex(restart.RestartError, "cursor"):
            restart.validate_envelope(value)
        # A fourth accepted event with contiguous clocks is still outside the schedule.
        value = wtw_envelope(3)
        value["state"]["accepted"] = accepted_rows(runner.EVENT_ROWS)
        value["next_event_index"] = 4
        value["head"]["time_s_hex"] = INTERVALS[3][1].hex()
        with self.assertRaises(restart.RestartError):
            restart.validate_envelope(value)
        value["next_event_index"] = 3  # nor may it hide behind the terminal cursor
        with self.assertRaises(restart.RestartError):
            restart.validate_envelope(value)

    def test_unexpected_rows_and_sequence_sha_mismatches_are_refused(self):
        def edited(change):
            value = wtw_envelope(2)
            change(value)
            return value

        def fourth_row(v):
            v["setup"]["sequence"]["events"].append(dict(FOUR[3]))

        def fourth_row_resealed(v):
            fourth_row(v)
            v["identity"]["sequence_sha256"] = restart.digest(restart.canonical(v["setup"]["sequence"]))

        def other_rain(v):
            v["setup"]["sequence"]["water_intensity_mm_h"] = 360.0

        cases = dict(fourth_row=fourth_row, fourth_row_resealed=fourth_row_resealed, other_rain=other_rain,
            wrong_sha=lambda v: v["identity"].update(sequence_sha256="0" * 64),
            no_sha=lambda v: v["identity"].pop("sequence_sha256"),
            row_file=lambda v: v["setup"]["sequence"]["events"][2].update(event_file="wind_1.yaml"),
            dropped_row=lambda v: v["setup"]["sequence"]["events"].pop(),
            no_events=lambda v: v["setup"]["sequence"].pop("events"),
            no_profile=lambda v: v["identity"].pop("profile"),
            current_profile=lambda v: v["identity"].update(profile=current.PROFILE),
            no_input_schema=lambda v: v["identity"].pop("input_schema"),
            current_input_schema=lambda v: v["identity"].update(input_schema=runner.CURRENT_INPUT_SCHEMA),
            no_sequence_schema=lambda v: v["identity"].pop("sequence_schema"),
            legacy_setup_schema=lambda v: v["setup"]["sequence"].update(schema=runner.PER_EVENT_SEQUENCE_SCHEMA),
            no_setup_sequence=lambda v: v["setup"].pop("sequence"),
            later_epoch=lambda v: v.update(epoch={"kind": "legacy_recovery", "prefix_accounting_complete": False}),
            partial_epoch=lambda v: v.update(epoch={"kind": "original", "prefix_accounting_complete": False}),
            truthy_epoch=lambda v: v.update(epoch={"kind": "original", "prefix_accounting_complete": 1}))
        for label, change in cases.items():
            with self.subTest(label=label), self.assertRaises(restart.RestartError):
                restart.validate_envelope(edited(change))

    def test_historical_envelopes_keep_four_events_and_cannot_be_relabelled(self):
        for cursor in range(5):
            value = legacy_envelope(cursor)
            restart.validate_envelope(value)
            self.assertEqual(restart.schedule_events(value), restart._EVENTS)
        self.assertNotIn(b"wtw", restart.canonical(legacy_envelope(4)))
        self.assertNotIn(b"profile", restart.canonical(legacy_envelope(4)["identity"]))
        # A historical record without any sequence in its setup is read exactly as before.
        bare = legacy_envelope(3)
        bare["setup"] = {}
        restart.validate_envelope(bare)
        # Its three accepted events are a four-event prefix, not a three-event completion.
        legacy3, three, four = legacy_envelope(3), parsed_wtw(), parse_sequence(V1, "wind")
        restart.check_schedule(legacy3, four)
        self.assertEqual([r["event_id"] for r in runner.remaining_events(four, legacy3["next_event_index"])], ["water_2"])
        with self.assertRaisesRegex(restart.RestartError, "different schedules"):
            restart.check_schedule(legacy3, three)
        with self.assertRaisesRegex(restart.RestartError, "different schedules"):
            restart.check_schedule(wtw_envelope(3), four)
        # Marking only part of a historical record as three-event is refused, not reinterpreted.
        for key, mark in (("profile", wtw.PROFILE), ("input_schema", wtw.INPUT_SCHEMA), ("sequence_schema", wtw.SEQUENCE_SCHEMA)):
            value = legacy_envelope(3)
            value["identity"][key] = mark
            with self.subTest(key=key), self.assertRaisesRegex(restart.RestartError, "incomplete or mixed"):
                restart.validate_envelope(value)

    def test_resume_after_water_1_runs_only_wind_2_and_terminal_is_complete(self):
        sequence = parsed_wtw()
        after_water = restart.validate_envelope(wtw_envelope(2))
        restart.check_schedule(after_water, sequence)
        self.assertEqual(after_water["head"]["time_s_hex"], INTERVALS[1][1].hex())
        todo = runner.remaining_events(sequence, after_water["next_event_index"])
        self.assertEqual([(r["event_id"], r["event_type"], r["event_file"]) for r in todo], [("wind_2", "wind", "wind_2.yaml")])
        self.assertFalse(runner.schedule_fully_accepted(sequence, after_water["state"]["accepted"]))
        self.assertEqual(after_water["state"]["counters"]["water_occurrences"], 1)  # restored, not re-run

        terminal = restart.validate_envelope(wtw_envelope(3))
        restart.check_schedule(terminal, sequence)
        self.assertEqual(runner.remaining_events(sequence, terminal["next_event_index"]), [])
        self.assertTrue(runner.schedule_fully_accepted(sequence, terminal["state"]["accepted"]))
        # The terminal clock is the native end of wind_2 and the full prefix from clock 0.
        self.assertEqual(terminal["head"]["time_s_hex"], INTERVALS[2][1].hex())
        self.assertEqual(terminal["state"]["accepted"][0]["clocks"]["start_s_hex"], (0.0).hex())
        self.assertEqual(terminal["state"]["accepted"][-1]["clocks"]["end_s_hex"], terminal["head"]["time_s_hex"])
        self.assertEqual(terminal["epoch"], {"kind": "original", "prefix_accounting_complete": True})
        for bad in (INTERVALS[1][1], INTERVALS[3][1], 0.0):
            value = wtw_envelope(3)
            value["head"]["time_s_hex"] = bad.hex()
            with self.subTest(clock=bad), self.assertRaises(restart.RestartError):
                restart.validate_envelope(value)
        value = wtw_envelope(3)  # a gap before wind_2 would lose settlement time
        value["state"]["accepted"][2]["clocks"] = runner._clock(INTERVALS[1][1] + 1.0, INTERVALS[2][1])
        with self.assertRaises(restart.RestartError):
            restart.validate_envelope(value)

    def test_published_record_binds_profile_schedule_and_inputs(self):
        value = wtw_envelope(2)
        with tempfile.TemporaryDirectory() as tmp:
            store = Path(tmp).resolve()
            receipts = dict(schema=restart.RECEIPTS_SCHEMA, occurrences=[], winds=[], closures=[], closure_history=[])
            value["receipts"]["sha256"] = restart.publish_record(store / value["receipts"]["file"], receipts)["sha256"]
            ref = restart.publish_record(store / "after_02_water_1.json", value)
            identity = wtw_identity()
            loaded, _receipts, _native = restart.read_restart(ref["path"], ref["sha256"], expected_identity=identity)
            self.assertEqual(restart.canonical(loaded), restart.canonical(value))
            self.assertEqual(loaded["setup"]["sequence"], parsed_wtw())
            restart.check_schedule(loaded, parsed_wtw())
            other_rain = dict(parsed_wtw(), water_intensity_mm_h=360.0)
            rebound = dict(
                legacy_identity={k: v for k, v in identity.items() if k not in ("profile", "input_schema", "sequence_schema")},
                current_profile=dict(identity, profile=current.PROFILE),
                current_inputs=dict(identity, input_schema=runner.CURRENT_INPUT_SCHEMA),
                four_event_sequence=dict(identity, sequence_sha256=restart.digest(restart.canonical(parse_sequence(V1, "wind")))),
                other_rain=dict(identity, sequence_sha256=restart.digest(restart.canonical(other_rain))),
                other_inputs=dict(identity, input_manifest_sha256="9" * 64),
                other_genesis=dict(identity, genesis_manifest_sha256="9" * 64),
                other_sources=dict(identity, source_lock_sha256="9" * 64))
            for label, other in rebound.items():
                with self.subTest(label=label), self.assertRaisesRegex(restart.RestartError, "identity differ"):
                    restart.read_restart(ref["path"], ref["sha256"], expected_identity=other)

    def test_coordinator_seals_and_checks_the_schedule_identity(self):
        prepare = inspect.getsource(runner._prepare)
        self.assertIn("sequence_sha256=digest(canonical(run.sequence))", prepare)
        self.assertIn("run.restart_identity.update(profile=run.profile, input_schema=manifest[\"schema\"]", prepare)
        self.assertIn("check_schedule(envelope, run.sequence)", prepare)
        self.assertLess(prepare.index("check_schedule(envelope, run.sequence)"), prepare.index("restore_restart(run, envelope"))
        self.assertIn('contract.get("commit_count") != 1', inspect.getsource(runner.verify_genesis))


if __name__ == "__main__":
    unittest.main()
