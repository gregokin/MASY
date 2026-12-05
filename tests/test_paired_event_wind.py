"""Per-event wind records are an explicit opt-in that cannot rebind, mix or go unhashed.

These are source-level checks of parsing, input admission, native occurrence
identity and the scalar restart identity. Nothing here runs transport or makes
a scientific claim about either wind direction.
"""
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from masy import paired_restart as restart
from masy import paired_terrain_runner as runner
from masy.paired_terrain_runner import PairedRunError, parse_sequence
from masy.sequential_terrain_cuda import SequentialWindOccurrence

CURRENT = runner.CURRENT_INPUT_SCHEMA
CONTROLS = (b'# water_duration_s=600\n# water_intensity_mm_h=360\n'
            b'# event_chunk_s=1\n# max_event_calls=7200\n# max_recession_occurrences=16\n'
            b'# water_movie_interval_s=10\n# recession_movie_interval_s=60\n'
            b'event_id,event_type,event_file\n')
V1 = (b'# schema=masy.paired_bare_sequence.v1\n' + CONTROLS +
      b'wind_1,wind,wind.yaml\nwater_1,water,\nwind_2,wind,wind.yaml\nwater_2,water,\n')
V1_NULL = V1.replace(b'wind.yaml', b'null.yaml')
V2 = (b'# schema=masy.paired_bare_sequence.v2\n' + CONTROLS +
      b'wind_1,wind,wind_1.yaml\nwater_1,water,\nwind_2,wind,wind_2.yaml\nwater_2,water,\n')
BOTH = {"wind_1.yaml": "1" * 64, "wind_2.yaml": "2" * 64}
# The exact v1 result as it was before the opt-in existed: no added key, no changed value.
V1_RESULT = dict(water_duration_s=600.0, water_intensity_mm_h=360.0, event_chunk_s=1.0, water_movie_interval_s=10.0,
    recession_movie_interval_s=60.0, max_event_calls=7200, max_recession_occurrences=16,
    events=[dict(event_id="wind_1", event_type="wind", event_file="wind.yaml"),
            dict(event_id="water_1", event_type="water", event_file=""),
            dict(event_id="wind_2", event_type="wind", event_file="wind.yaml"),
            dict(event_id="water_2", event_type="water", event_file="")])


def wind_yaml(blocks):
    """``blocks``: (shear velocity, native direction, duration) text triples."""
    return ('wind_forcing:\n  blocks:\n' + ''.join(
        f'  - shear_velocity_m_s: {u}\n    direction_deg: {d}\n    duration_s: {t}\n' for u, d, t in blocks)).encode()


FIRST = wind_yaml([("0.5", "90", "600")] * 2)                              # native downwind 90, 1200 s
SECOND = wind_yaml([("0.5", "270", "600")] * 5 + [("0.5", "270", "250")])  # native downwind 270, 3250 s
REUSED = wind_yaml([("0.5", "135", "600")] * 3)
NULL = wind_yaml([("0", "135" if i % 2 == 0 else "225", "600") for i in range(12)])


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def write_inputs(root, *, schema=CURRENT, scenario=V2, extra=None, kind="wind", digests=None, skip=(), genesis=None):
    """A real manifest over real wind/sequence bytes; soil and case bodies are labelled placeholders."""
    root = Path(root).resolve()
    bodies = {name: b"labelled validator fixture\n" for name in (*runner.REQUIRED_FILES, "case/case.yaml")}
    bodies.update({"wind.yaml": REUSED, "null.yaml": NULL, "scenario.csv": scenario})
    bodies.update({"wind_1.yaml": FIRST, "wind_2.yaml": SECOND} if extra is None else extra)
    files = {}
    for name, body in bodies.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        if name not in skip:
            path.write_bytes(body)
        files[name] = sha(body)
    files.update(digests or {})
    controls = {"friction_factor": 5.0}
    if schema == CURRENT:
        controls["hydraulics"] = {"kind": "local_inertial"}
    raw = json.dumps({"schema": schema, "controls": controls, "files": files, "scenario_kind": kind,
                      "genesis": {"directory": genesis or str(root), "manifest_sha256": "a" * 64}}).encode()
    (root / "input_manifest.json").write_bytes(raw)
    return root, sha(raw)


def validate(root, digest, schema=CURRENT):
    return runner.validate_inputs(root, digest, schema=schema)


class SequenceV2Tests(unittest.TestCase):
    def v2(self, raw=V2, kind="wind", schema=CURRENT, files=BOTH):
        return parse_sequence(raw, kind, input_schema=schema, files=files)

    def test_v2_names_one_record_per_wind_event_with_the_same_rain_controls(self):
        p = self.v2()
        self.assertEqual([(e["event_id"], e["event_type"], e["event_file"]) for e in p["events"]],
            [("wind_1", "wind", "wind_1.yaml"), ("water_1", "water", ""),
             ("wind_2", "wind", "wind_2.yaml"), ("water_2", "water", "")])
        self.assertEqual(p["schema"], "masy.paired_bare_sequence.v2")
        old = parse_sequence(V1, "wind")
        self.assertEqual({k: v for k, v in p.items() if k not in ("events", "schema")},
                         {k: v for k, v in old.items() if k != "events"})
        with self.assertRaises(PairedRunError):  # still no calendar
            self.v2(V2.replace(b'# event_chunk_s=1', b'# start_date=2026-01-01\n# event_chunk_s=1'))

    def test_v1_result_and_its_restart_digest_are_unchanged(self):
        for parsed in (parse_sequence(V1, "wind"),
                       parse_sequence(V1, "wind", input_schema=CURRENT, files={"wind.yaml": "0" * 64}),
                       parse_sequence(V1, "wind", input_schema=runner.INPUT_SCHEMA, files={})):
            self.assertEqual(parsed, V1_RESULT)
            self.assertEqual(list(parsed), list(V1_RESULT))
            self.assertNotIn("schema", parsed)
            self.assertEqual(restart.canonical(parsed), restart.canonical(V1_RESULT))
        null = parse_sequence(V1_NULL, "null")
        self.assertEqual([e["event_file"] for e in null["events"]], ["null.yaml", "", "null.yaml", ""])
        self.assertEqual(null["events"][0]["event_file"], null["events"][2]["event_file"])
        for raw, kind in ((V1, "null"), (V1_NULL, "wind")):
            with self.assertRaises(PairedRunError):
                parse_sequence(raw, kind)

    def test_v2_is_refused_without_its_exact_input_context(self):
        with self.assertRaises(PairedRunError):
            parse_sequence(V2, "wind")  # the old two-argument call never admits it
        for kwargs in (dict(schema=runner.INPUT_SCHEMA), dict(schema=None), dict(files=None), dict(files={}),
                       dict(files={"wind_1.yaml": "1" * 64}), dict(files={"wind_2.yaml": "2" * 64}),
                       dict(kind="null")):
            with self.subTest(kwargs=kwargs), self.assertRaises(PairedRunError):
                self.v2(**kwargs)

    def test_v1_cannot_silently_ignore_declared_per_event_records(self):
        for files in (BOTH, {"wind_1.yaml": "1" * 64}):
            with self.assertRaises(PairedRunError):
                parse_sequence(V1, "wind", input_schema=CURRENT, files=files)

    def test_malformed_mixed_and_path_rows_are_refused(self):
        row1, row2 = b'wind_1,wind,wind_1.yaml\n', b'wind_2,wind,wind_2.yaml\n'
        edits = ((row1, b'wind_1,wind,wind.yaml\n'), (row2, b'wind_2,wind,wind.yaml\n'),
                 (row1, b'wind_1,wind,wind_2.yaml\n'), (row2, b'wind_2,wind,wind_1.yaml\n'),
                 (row1, b'wind_1,wind,./wind_1.yaml\n'), (row1, b'wind_1,wind,case/wind_1.yaml\n'),
                 (row2, b'wind_2,wind,../wind_2.yaml\n'), (row2, b'wind_2,wind,/wind_2.yaml\n'),
                 (row2, b'wind_2,wind,null.yaml\n'), (row2, b'wind_2,wind,\n'), (row2, b''),
                 (row1, b'wind_1,wind,wind_1.yaml,\n'), (row1, b'wind_1,wind, wind_1.yaml\n'),
                 (row2, b'wind_2,wind,wind_2.yaml\nwind_3,wind,wind_2.yaml\n'),
                 (b'water_1,water,\n', b'water_1,water,wind_2.yaml\n'),
                 (b'.v2\n', b'.v3\n'), (b'.v2\n', b'.v2 \n'), (b'water_2,water,\n', b'water_2,water,'))
        for old, new in edits:
            self.assertIn(old, V2)
            with self.subTest(new=new), self.assertRaises(PairedRunError):
                self.v2(V2.replace(old, new, 1))
        swapped = V2.replace(row1, b'X').replace(row2, row1).replace(b'X', row2)
        with self.assertRaises(PairedRunError):
            self.v2(swapped)
        with self.assertRaises(PairedRunError):
            self.v2(V2.replace(b'\n', b'\r\n'))


class InputAdmissionTests(unittest.TestCase):
    def test_current_schema_admits_both_hashed_records(self):
        with tempfile.TemporaryDirectory() as tmp:
            root, digest = write_inputs(tmp)
            _root, record, _sha = validate(root, digest)
            self.assertEqual(record["files"]["wind_1.yaml"], sha(FIRST))
            self.assertEqual(record["files"]["wind_2.yaml"], sha(SECOND))
            self.assertNotEqual(record["files"]["wind_1.yaml"], record["files"]["wind_2.yaml"])
            for name in runner.REQUIRED_FILES:  # the legacy required set stays required
                self.assertIn(name, record["files"])

    def test_placeholder_legacy_fixture_is_still_validated_by_metadata_only(self):
        for schema in (runner.INPUT_SCHEMA, CURRENT):
            with self.subTest(schema=schema), tempfile.TemporaryDirectory() as tmp:
                root, digest = write_inputs(tmp, schema=schema, scenario=b"labelled validator fixture\n", extra={})
                validate(root, digest, schema)

    def test_old_input_schema_refuses_the_new_names(self):
        with tempfile.TemporaryDirectory() as tmp:
            root, digest = write_inputs(tmp, schema=runner.INPUT_SCHEMA)
            with self.assertRaisesRegex(PairedRunError, "unexpected or unsafe input path"):
                runner.validate_inputs(root, digest)
        with tempfile.TemporaryDirectory() as tmp:  # and a current manifest is not an old one
            root, digest = write_inputs(tmp)
            with self.assertRaises(PairedRunError):
                runner.validate_inputs(root, digest)

    def test_one_record_without_the_other_is_refused(self):
        for only in ("wind_1.yaml", "wind_2.yaml"):
            with self.subTest(only=only), tempfile.TemporaryDirectory() as tmp:
                root, digest = write_inputs(tmp, extra={only: FIRST})
                with self.assertRaisesRegex(PairedRunError, "together"):
                    validate(root, digest)

    def test_sequence_and_declared_records_cannot_be_mixed(self):
        with tempfile.TemporaryDirectory() as tmp:  # both records hashed, but the sequence reuses wind.yaml
            root, digest = write_inputs(tmp, scenario=V1)
            with self.assertRaisesRegex(PairedRunError, "sequence"):
                validate(root, digest)
        with tempfile.TemporaryDirectory() as tmp:  # v2 sequence without the records: metadata passes, parsing refuses
            root, digest = write_inputs(tmp, extra={})
            _root, record, _sha = validate(root, digest)
            with self.assertRaises(PairedRunError):
                parse_sequence((root / "scenario.csv").read_bytes(), record["scenario_kind"],
                               input_schema=record["schema"], files=record["files"])
        with tempfile.TemporaryDirectory() as tmp:  # no null variant of the opt-in exists
            root, digest = write_inputs(tmp, kind="null")
            with self.assertRaises(PairedRunError):
                validate(root, digest)
        with tempfile.TemporaryDirectory() as tmp:
            mixed = V2.replace(b'wind_2,wind,wind_2.yaml', b'wind_2,wind,wind.yaml')
            root, digest = write_inputs(tmp, scenario=mixed)
            with self.assertRaises(PairedRunError):
                validate(root, digest)

    def test_unhashed_changed_missing_and_symlinked_records_are_refused(self):
        for bad in ("", None, "0" * 63, "A" * 64, sha(FIRST).upper()):
            with self.subTest(digest=bad), tempfile.TemporaryDirectory() as tmp:
                root, digest = write_inputs(tmp, digests={"wind_2.yaml": bad})
                with self.assertRaises(PairedRunError):
                    validate(root, digest)
        with tempfile.TemporaryDirectory() as tmp:
            root, digest = write_inputs(tmp)
            (root / "wind_2.yaml").write_bytes(SECOND.replace(b"270", b"271"))
            with self.assertRaisesRegex(PairedRunError, "wind_2.yaml"):
                validate(root, digest)
        with tempfile.TemporaryDirectory() as tmp:  # the second record silently being the first
            root, digest = write_inputs(tmp)
            (root / "wind_2.yaml").write_bytes(FIRST)
            with self.assertRaises(PairedRunError):
                validate(root, digest)
        with tempfile.TemporaryDirectory() as tmp:
            root, digest = write_inputs(tmp, skip=("wind_1.yaml",))
            with self.assertRaises((PairedRunError, FileNotFoundError)):
                validate(root, digest)
        with tempfile.TemporaryDirectory() as tmp:
            root, digest = write_inputs(tmp)
            (root / "wind_2.yaml").unlink()
            (root / "wind_2.yaml").symlink_to(root / "wind_1.yaml")
            with self.assertRaises((PairedRunError, OSError)):
                validate(root, digest)

    def test_generic_root_paths_are_not_broadened(self):
        for name in ("wind_3.yaml", "wind_0.yaml", "wind_1.yml", "Wind_1.yaml", "extra/wind_1.yaml", "wind_1.yaml.bak"):
            with self.subTest(name=name), tempfile.TemporaryDirectory() as tmp:
                root, digest = write_inputs(tmp, extra={"wind_1.yaml": FIRST, "wind_2.yaml": SECOND, name: FIRST})
                with self.assertRaisesRegex(PairedRunError, "unexpected or unsafe input path"):
                    validate(root, digest)

    def test_frozen_copy_carries_and_reverifies_both_records(self):
        with tempfile.TemporaryDirectory() as tmp:
            root, digest = write_inputs(Path(tmp) / "inputs")
            frozen, record, _sha = runner.freeze_inputs(validate(root, digest), Path(tmp) / "frozen", validator=validate)
            self.assertEqual((frozen / "wind_1.yaml").read_bytes(), FIRST)
            self.assertEqual((frozen / "wind_2.yaml").read_bytes(), SECOND)
            sequence = parse_sequence((frozen / "scenario.csv").read_bytes(), record["scenario_kind"],
                                      input_schema=record["schema"], files=record["files"])
            occurrences = runner.prepare_wind_occurrences(frozen, sequence, record["files"], SequentialWindOccurrence.read)
            self.assertEqual([o.reference for o in occurrences.values()], ["wind_1.yaml", "wind_2.yaml"])


class OccurrenceTests(unittest.TestCase):
    def prepared(self, tmp, **kwargs):
        root, digest = write_inputs(tmp, **kwargs)
        schema = kwargs.get("schema", CURRENT)
        _root, record, _sha = validate(root, digest, schema)
        sequence = parse_sequence((root / "scenario.csv").read_bytes(), record["scenario_kind"],
                                  input_schema=record["schema"], files=record["files"])
        return root, record, sequence

    def test_each_row_is_its_own_native_occurrence_from_its_own_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            root, record, sequence = self.prepared(tmp)
            got = runner.prepare_wind_occurrences(root, sequence, record["files"], SequentialWindOccurrence.read)
            self.assertEqual(list(got), ["wind_1", "wind_2"])
            first, second = got["wind_1"], got["wind_2"]
            self.assertIs(type(first), SequentialWindOccurrence)
            self.assertIs(type(second), SequentialWindOccurrence)
            # Native parsed forcing, not the text: direction and duration differ per event.
            self.assertEqual([float(b.direction_deg) for b in first.blocks], [90.0] * 2)
            self.assertEqual([float(b.direction_deg) for b in second.blocks], [270.0] * 6)
            self.assertEqual([float(b.duration_s) for b in first.blocks], [600.0] * 2)
            self.assertEqual([float(b.duration_s) for b in second.blocks], [600.0] * 5 + [250.0])
            self.assertEqual((first.declared_duration_s, second.declared_duration_s), (1200.0, 3250.0))
            self.assertTrue(all(float(b.shear_velocity_m_s) == 0.5 for b in [*first.blocks, *second.blocks]))
            self.assertEqual((first.index, first.occurrence_id, first.reference, first.sha256),
                             (0, "wind_1", "wind_1.yaml", sha(FIRST)))
            self.assertEqual((second.index, second.occurrence_id, second.reference, second.sha256),
                             (1, "wind_2", "wind_2.yaml", sha(SECOND)))
            self.assertNotEqual(first.sha256, second.sha256)
            self.assertNotEqual(first.occurrence_sha256, second.occurrence_sha256)
            # The identity is the native reader's own, retained unchanged.
            for event_id, index, name in (("wind_1", 0, "wind_1.yaml"), ("wind_2", 1, "wind_2.yaml")):
                direct = SequentialWindOccurrence.read(root / name, index=index, occurrence_id=event_id)
                self.assertEqual(got[event_id].record(), direct.record())
                self.assertEqual(got[event_id].occurrence_sha256, direct.occurrence_sha256)
            # Neither occurrence is the other's file under its own identity.
            crossed = SequentialWindOccurrence.read(root / "wind_1.yaml", index=1, occurrence_id="wind_2")
            self.assertNotEqual(second.occurrence_sha256, crossed.occurrence_sha256)

            records = runner.wind_event_records(got, 100.0)
            self.assertEqual([(r["event_id"], r["event_file"], r["file_sha256"], r["occurrence_sha256"]) for r in records],
                [("wind_1", "wind_1.yaml", sha(FIRST), first.occurrence_sha256),
                 ("wind_2", "wind_2.yaml", sha(SECOND), second.occurrence_sha256)])
            self.assertEqual([(r["blocks"], r["declared_duration_s"], r["accounting_steps"]) for r in records],
                             [(2, 1200.0, 14), (6, 3250.0, 39)])
            json.dumps(records, allow_nan=False)
            restart.canonical(records)

    def test_v1_reuse_and_null_keep_the_legacy_occurrences(self):
        for scenario, kind, name, body in ((V1, "wind", "wind.yaml", REUSED), (V1_NULL, "null", "null.yaml", NULL)):
            for schema in (runner.INPUT_SCHEMA, CURRENT):
                with self.subTest(kind=kind, schema=schema), tempfile.TemporaryDirectory() as tmp:
                    root, record, sequence = self.prepared(tmp, schema=schema, scenario=scenario, kind=kind, extra={})
                    got = runner.prepare_wind_occurrences(root, sequence, record["files"], SequentialWindOccurrence.read)
                    # Exactly what the runner did before: the same file twice, index 0 then 1.
                    legacy = {eid: SequentialWindOccurrence.read(root / name, index=i, occurrence_id=eid)
                              for i, eid in enumerate(("wind_1", "wind_2"))}
                    self.assertEqual(list(got), list(legacy))
                    self.assertEqual({k: v.record() for k, v in got.items()},
                                     {k: v.record() for k, v in legacy.items()})
                    first, second = got["wind_1"], got["wind_2"]
                    self.assertEqual((first.index, second.index), (0, 1))
                    self.assertEqual((first.reference, second.reference), (name, name))
                    self.assertEqual((first.sha256, second.sha256), (sha(body), sha(body)))
                    self.assertEqual([b.record() for b in first.blocks], [b.record() for b in second.blocks])
                    self.assertNotEqual(first.occurrence_sha256, second.occurrence_sha256)
                    if kind == "null":
                        self.assertEqual(len(first.blocks), 12)
                        self.assertTrue(all(b.shear_velocity_m_s == 0 for b in [*first.blocks, *second.blocks]))
                        self.assertEqual(first.declared_duration_s, 7200.0)
                    # Same forcing: the maximum is the first occurrence's bound, as before.
                    self.assertEqual(runner.wind_accounting_step_bound(got.values(), 100.0),
                                     runner.wind_block_accounting_steps(first, 100.0))

    def test_record_differing_from_the_manifest_or_too_long_is_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            root, record, sequence = self.prepared(tmp)
            read = SequentialWindOccurrence.read
            for name in ("wind_1.yaml", "wind_2.yaml"):
                with self.subTest(wrong_hash=name), self.assertRaisesRegex(PairedRunError, "differs from the manifest"):
                    runner.prepare_wind_occurrences(root, sequence, {**record["files"], name: "f" * 64}, read)
                missing = {k: v for k, v in record["files"].items() if k != name}
                with self.subTest(missing=name), self.assertRaises(PairedRunError):
                    runner.prepare_wind_occurrences(root, sequence, missing, read)
            # The two hashes exchanged in the manifest are not accepted for the other file.
            exchanged = {**record["files"], "wind_1.yaml": sha(SECOND), "wind_2.yaml": sha(FIRST)}
            with self.assertRaises(PairedRunError):
                runner.prepare_wind_occurrences(root, sequence, exchanged, read)
            # A row cannot be pointed at an undeclared or nested path by an altered parsed sequence.
            for name in ("case/case.yaml", "../wind_1.yaml", "wind_3.yaml", ""):
                altered = dict(sequence, events=[dict(e, event_file=name) if e["event_id"] == "wind_2" else e
                                                 for e in sequence["events"]])
                with self.subTest(path=name), self.assertRaises(PairedRunError):
                    runner.prepare_wind_occurrences(root, altered, {**record["files"], name: "f" * 64}, read)
        with tempfile.TemporaryDirectory() as tmp:
            long = wind_yaml([("0.5", "270", "600")] * (runner.MAX_WIND_BLOCKS + 1))
            root, record, sequence = self.prepared(tmp, extra={"wind_1.yaml": FIRST, "wind_2.yaml": long})
            # Refused by this runner's 24-block cap, or earlier by the native parser if it has its own.
            with self.assertRaises((PairedRunError, ValueError)):
                runner.prepare_wind_occurrences(root, sequence, record["files"], SequentialWindOccurrence.read)

    def test_accounting_bound_is_the_longer_event_in_either_order(self):
        def legacy_first_only(occurrence, outer_s):
            outer, total = Fraction(outer_s), 0
            for block in occurrence.blocks:
                quotient = Fraction(block.duration_s) / outer
                total += -(-quotient.numerator // quotient.denominator) + 1
            return total

        for extra, expected in (({"wind_1.yaml": FIRST, "wind_2.yaml": SECOND}, (14, 39)),
                                ({"wind_1.yaml": SECOND, "wind_2.yaml": FIRST}, (39, 14))):
            with self.subTest(expected=expected), tempfile.TemporaryDirectory() as tmp:
                root, record, sequence = self.prepared(tmp, extra=extra)
                got = runner.prepare_wind_occurrences(root, sequence, record["files"], SequentialWindOccurrence.read)
                # outer 100 s: ceil(600/100)+1 = 7 per block, ceil(250/100)+1 = 4.
                steps = tuple(runner.wind_block_accounting_steps(o, 100.0) for o in got.values())
                self.assertEqual(steps, expected)
                self.assertEqual(steps, tuple(legacy_first_only(o, 100.0) for o in got.values()))
                self.assertEqual(runner.wind_accounting_step_bound(got.values(), 100.0), 39)
                self.assertEqual(runner.wind_accounting_step_bound(reversed(list(got.values())), 100.0), 39)
                # The old first-only choice would under-admit the longer second event.
                if expected[0] < expected[1]:
                    self.assertLess(legacy_first_only(got["wind_1"], 100.0),
                                    runner.wind_accounting_step_bound(got.values(), 100.0))
                # A non-dividing step: ceil(600/7)+1 = 87, ceil(250/7)+1 = 37 -> 2*87 and 5*87+37.
                self.assertEqual(runner.wind_accounting_step_bound(got.values(), 7), 5 * 87 + 37)
                self.assertEqual(sorted(runner.wind_block_accounting_steps(o, 7) for o in got.values()),
                                 [2 * 87, 5 * 87 + 37])
                # An inexact binary step is taken exactly, as the existing formula does.
                self.assertEqual(runner.wind_accounting_step_bound(got.values(), 0.1),
                                 max(legacy_first_only(o, 0.1) for o in got.values()))


class RestartBindingTests(unittest.TestCase):
    """The existing identity law already binds the new records; nothing new is sealed here.

    ``_prepare`` puts the externally supplied manifest SHA256 and the digest of the
    parsed sequence into the restart identity. The dictionary below repeats only
    those two input-derived fields beside a fixed remainder.
    """

    def identity(self, tmp, **kwargs):
        # One fixed genesis reference, so only wind and sequence bytes separate the manifests.
        root, digest = write_inputs(tmp, genesis="/fixed/relaxed_genesis", **kwargs)
        _root, record, _sha = validate(root, digest)
        sequence = parse_sequence((root / "scenario.csv").read_bytes(), record["scenario_kind"],
                                  input_schema=record["schema"], files=record["files"])
        return dict(schema="masy.paired_restart_identity.v1", source_lock_sha256="e" * 64,
                    input_manifest_sha256=digest, genesis_manifest_sha256="a" * 64,
                    sequence_sha256=restart.digest(restart.canonical(sequence)))

    def envelope(self, identity):
        """Cursor 2: wind_1 and water_1 accepted, the second wind still to run."""
        intervals = ((0.0, 1200.0), (1200.0, 3923.5))
        state = dict(accepted=[dict(event_id=k, event_type=t, clocks=runner._clock(*intervals[i]))
                               for i, (k, t) in enumerate(runner.EVENT_ROWS[:2])],
            counters={"water_occurrences": 1}, rain_m3=1.0, drainage_m3=0.25, export_m3=0.5,
            water_export_exact=Fraction(1, 2), sediment_export_exact=[Fraction(1, 7)],
            wind_export_exact=[Fraction(0)], wind_input_exact=[Fraction(0)])
        return dict(schema=restart.SCHEMA, identity=identity,
            native=dict(directory="after_02_water_1.native", manifest_sha256="b" * 64),
            receipts=dict(file="after_02_water_1.receipts.json", sha256="c" * 64), next_event_index=2,
            head=dict(role="boundary", time_s_hex=intervals[-1][-1].hex(), topology_sha256="d" * 64),
            state=state, setup={}, initial_inventory_hex=[(5.0).hex()],
            epoch={"kind": "original", "prefix_accounting_complete": True}, outputs={}, parent_envelope_sha256=None)

    def test_cursor_before_the_second_wind_cannot_adopt_other_forcing(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            original = self.identity(tmp / "original")
            value = self.envelope(original)
            (tmp / "restart").mkdir()
            store = (tmp / "restart").resolve()
            receipts = dict(schema=restart.RECEIPTS_SCHEMA, occurrences=[], winds=[], closures=[], closure_history=[])
            value["receipts"]["sha256"] = restart.publish_record(store / value["receipts"]["file"], receipts)["sha256"]
            ref = restart.publish_record(store / "after_02_water_1.json", value)

            loaded, _receipts, _native = restart.read_restart(ref["path"], ref["sha256"], expected_identity=original)
            self.assertEqual(loaded["next_event_index"], 2)
            self.assertEqual(runner.EVENT_ROWS[loaded["next_event_index"]][0], "wind_2")
            # Rebuilding the same inputs elsewhere gives the same input-derived identity fields.
            again = self.identity(tmp / "again")
            self.assertEqual((again["input_manifest_sha256"], again["sequence_sha256"]),
                             (original["input_manifest_sha256"], original["sequence_sha256"]))

            rebound = dict(
                second_direction=dict(extra={"wind_1.yaml": FIRST, "wind_2.yaml": SECOND.replace(b"270", b"90")}),
                second_duration=dict(extra={"wind_1.yaml": FIRST, "wind_2.yaml": wind_yaml([("0.5", "270", "600")] * 6)}),
                first_changed_after_it_ran=dict(extra={"wind_1.yaml": wind_yaml([("0.5", "45", "600")] * 2),
                                                       "wind_2.yaml": SECOND}),
                records_exchanged=dict(extra={"wind_1.yaml": SECOND, "wind_2.yaml": FIRST}),
                second_is_first=dict(extra={"wind_1.yaml": FIRST, "wind_2.yaml": FIRST}),
                legacy_reuse=dict(scenario=V1, extra={}),
                other_rain=dict(scenario=V2.replace(b"water_intensity_mm_h=360", b"water_intensity_mm_h=180")))
            seen = {original["input_manifest_sha256"]}
            for label, kwargs in rebound.items():
                with self.subTest(label=label):
                    other = self.identity(tmp / label, **kwargs)
                    self.assertNotEqual(other["input_manifest_sha256"], original["input_manifest_sha256"])
                    self.assertNotIn(other["input_manifest_sha256"], seen)
                    seen.add(other["input_manifest_sha256"])
                    with self.assertRaisesRegex(restart.RestartError, "identity differ"):
                        restart.read_restart(ref["path"], ref["sha256"], expected_identity=other)
            # The sequence digest alone separates the opt-in from legacy reuse and from other rain.
            for label in ("legacy_reuse", "other_rain"):
                other = self.identity(tmp / (label + "_again"), **rebound[label])
                self.assertNotEqual(other["sequence_sha256"], original["sequence_sha256"])
            # Even a forged matching manifest hash cannot carry a different sequence across.
            forged = dict(self.identity(tmp / "forged", scenario=V1, extra={}),
                          input_manifest_sha256=original["input_manifest_sha256"])
            with self.assertRaisesRegex(restart.RestartError, "identity differ"):
                restart.read_restart(ref["path"], ref["sha256"], expected_identity=forged)

    def test_v2_keeps_the_fixed_event_cursor_of_the_restart_envelope(self):
        sequence = parse_sequence(V2, "wind", input_schema=CURRENT, files=BOTH)
        self.assertEqual(tuple(e["event_id"] for e in sequence["events"]), restart._EVENTS)
        self.assertEqual(tuple((e["event_id"], e["event_type"]) for e in sequence["events"]), runner.EVENT_ROWS)
        value = self.envelope({"schema": "masy.paired_restart_identity.v1"})
        restart.validate_envelope(value)
        value["next_event_index"] = 3  # a cursor past the accepted prefix would skip wind_2
        with self.assertRaises(restart.RestartError):
            restart.validate_envelope(value)


if __name__ == "__main__":
    unittest.main()
