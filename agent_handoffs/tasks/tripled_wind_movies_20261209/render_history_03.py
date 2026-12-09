"""Recover only the missing constant-time movie from authenticated saved fields.

Reuses the accepted 2026-12-04 plotting and Fraction/sample-hold conventions.
No model imports, native mutations, spatial interpolation or inferred surfaces.
"""
from pathlib import Path
from fractions import Fraction
import argparse
import bisect
import hashlib
import importlib.util
import json
import math
import os
import sys

TASK = Path(__file__).resolve().parent
TASKS = TASK.parent
RUN = TASKS / "tripled_rain_pair_20261207/wind_1080/full_01_LOCAL_ONLY"
HISTORY = RUN / "model/surface_history_LOCAL_ONLY"
OUTPUT = RUN.parent / "movies_01_LOCAL_ONLY"
PROOF = TASKS / "null_successor_telemetry_20261209/predecessor_verified_LOCAL_ONLY.json"
GUARD = TASKS / "telemetry_recovery_20261208/cases/gpu1/guard_exit_LOCAL_ONLY.json"
EVENTS = ["wind_1", "water_1", "wind_2", "water_2"]
LOCK_SHA = "47fc50b75dee91e479dee6cbaf6f0051876ca05fb817c409a8608b6a4f16d2c1"
INPUT_SHA = "c50db994282b9b85d8e22384e455cbc2308cffac1768ba0f39c547a68a262707"
HOLDER_SHA = "e95e4c2acdb5885ca6a0f04cf39b223eff51747dc5e1ca3fd0b4962ff83de552"
CODEC_SHA = "6c64a07c597624e53babf120fe935ae2c2af4033d0b89b295b4aab60ec0ee08a"
PROFILE = "masy.paired_terrain_runner.current_20261203.cuda.v1"
MAX_JSON = 64 << 20
PREFIX = "wind_water_wind_water_"
OLD_LABELS = ("total_elevation", "delta_elevation", "water_depth", "triptych", "triptych_15s_all_saved_states")
FINAL_NAME = PREFIX + "triptych_15s_constant_model_time.mp4"
OLD_PARTIAL_NAME = PREFIX + "triptych_15s_constant_model_time.partial.mp4"
RETRY_PARTIAL_NAME = PREFIX + "triptych_15s_constant_model_time.retry02.partial.mp4"
PREVIOUS_SOURCE_SHA = "b6d6f5f344f4c7137b4c740b0aa1df9769ff2f734a33759dbb93ac1c25a65a57"
PREVIOUS_PLAN_SHA = "aaa73a206089f187236a46d4b05dad405144f5621d5a546a03b3cbbcdb9a7fb1"


def require(ok, why):
    if not ok:
        raise ValueError(why)


def sha(path):
    p = Path(path)
    require(not p.is_symlink() and p.is_file(), "plain source/evidence file required")
    digest = hashlib.sha256()
    with p.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def read_json(path, cap=MAX_JSON):
    p = Path(path)
    require(not p.is_symlink() and p.is_file() and p.stat().st_size <= cap, "bounded regular JSON required")
    raw = p.read_bytes()
    require(len(raw) <= cap, "JSON grew past cap")

    def reject(value):
        raise ValueError("nonfinite JSON: " + value)

    def number(value):
        n = float(value)
        require(math.isfinite(n), "nonfinite JSON number")
        return n

    return json.loads(raw, parse_constant=reject, parse_float=number)


def load_plan(path, expected):
    require(sha(path) == expected, "externally approved rendering plan changed")
    p = read_json(path, 1 << 20)
    require(set(p) == {"schema", "history", "output", "proof", "guard_exit", "result", "codec", "fps", "references", "recovery_baseline"}
        and p["schema"] == "masy.single_complete_history_render_recovery_plan.v1", "render recovery plan schema/keys differ")
    require(type(p["fps"]) is int and 1 <= p["fps"] <= 30, "bounded ordinary fps required")
    require((p["history"], p["output"], p["proof"], p["guard_exit"], p["result"]) ==
        tuple(map(str, (HISTORY, OUTPUT, PROOF, GUARD, RUN / "model/result.json"))), "only the authorized complete wind1080 history/output")
    require(type(p["references"]) is list and 1 <= len(p["references"]) <= 32, "bounded source/evidence census required")
    refs = {}
    for row in p["references"]:
        require(set(row) == {"path", "sha256"} and type(row["path"]) is str
            and str(Path(row["path"]).resolve()) == row["path"], "canonical reference required")
        require(row["path"] not in refs and sha(row["path"]) == row["sha256"], "changed or duplicate render reference")
        refs[row["path"]] = row["sha256"]
    required = {str(Path(__file__).resolve()), p["proof"], p["guard_exit"], p["result"], p["codec"]["path"], p["recovery_baseline"]}
    required.update(str(HISTORY / name) for name in ("manifest.json", "index.jsonl", "static.npz"))
    require(required <= refs.keys() and p["codec"]["sha256"] == CODEC_SHA
        and refs[p["codec"]["path"]] == CODEC_SHA, "complete pinned sources/evidence/codec required")
    return p, refs


def completion(proof, guard, native, *, receipt_hashes, manifest_sha256):
    """Pure metadata gate; Root independently derived original-parent completion."""
    require(proof.get("completion_verified") is True and proof.get("genuine_original_parent_wait") is True
        and proof.get("run_dir") == str(RUN), "independently verified predecessor proof required")
    require((proof.get("lock_sha256"), proof.get("inputs_sha256"), proof.get("initial_holder_digest_sha256")) ==
        (LOCK_SHA, INPUT_SHA, HOLDER_SHA), "completion proof source/input/initial holder differs")
    require(proof.get("receipts") == receipt_hashes, "native/guard/original wait evidence changed after independent verification")
    require(all(guard.get(k) is True for k in ("success", "complete", "physical_completion_claimed", "sources_unchanged_at_exit"))
        and type(guard.get("model_exit_code")) is int and guard["model_exit_code"] == 0
        and guard.get("violations") == [] and guard.get("errors") == [] and guard.get("pause") is None
        and guard.get("hold_error") is False and guard.get("held_at_exit") is False
        and guard.get("reaping", {}).get("verified") is True
        and guard["reaping"].get("original_popen_verified") is True, "effective guard completion/reaping required")
    require(all(native.get(k) is True for k in ("complete", "physical_complete", "movie_history_complete", "prefix_accounting_complete"))
        and native.get("profile") == PROFILE and native.get("scenario_kind") == "wind"
        and native.get("plants") is False and "verification_failure" not in native
        and native.get("source_lock", {}).get("lock_sha256") == LOCK_SHA
        and native.get("input_manifest_sha256") == INPUT_SHA
        and native.get("initial_full_holder_digest", {}).get("sha256") == HOLDER_SHA
        and native.get("sediment_budget", {}).get("closes_within_native_bounds") is True,
        "exact accepted full native run required")
    require(native.get("movie_history", {}).get("manifest_sha256") == manifest_sha256
        and native["movie_history"].get("complete") is True, "native result does not bind the complete saved history")


def validate_rows(rows, native):
    require(0 < len(rows) <= 2048 and rows[0]["phase"] == "initial"
        and rows[0]["physical_time_s_hex"] == (0.0).hex(), "complete native history must start at initial clock zero")
    events = native["accepted_events"]
    require([e["event_id"] for e in events] == EVENTS and
        [e["event_type"] for e in events] == ["wind", "water", "wind", "water"], "exact ordered four-event completion required")
    boundaries = [r for r in rows if r["phase"] == "boundary"]
    require([r["event_id"] for r in boundaries] == EVENTS, "four exact accepted saved boundaries required")
    previous = Fraction(0)
    for row, event in zip(boundaries, events):
        c = event["clocks"]
        start, end = Fraction(float.fromhex(c["start_s_hex"])), Fraction(float.fromhex(c["end_s_hex"]))
        require(start == previous and end >= start and Fraction(c["realized_elapsed_s"]) == end - start
            and row["physical_time_s_hex"] == c["end_s_hex"], "accepted native clock gap/replay or saved boundary mismatch")
        previous = end
    require(rows[-1]["physical_time_s_hex"] == events[-1]["clocks"]["end_s_hex"], "final native history clock differs")
    previous = Fraction(-1)
    for row in rows:
        require(math.isfinite(row["physical_time_s"]) and float(row["physical_time_s"]).hex() == row["physical_time_s_hex"], "saved native time/hex differs")
        t = Fraction(float.fromhex(row["physical_time_s_hex"]))
        require(t >= previous, "saved native clock decreases")
        previous = t
    require(native["movie_history"].get("frame_count") == len(rows), "native/history saved-frame census differs")


def exact(value):
    return f"{value.numerator}/{value.denominator}"


def event_label(event_id, phase):
    return event_id or ("final landscape" if phase == "final" else "initial landscape")


def uniform_mapping(rows, events, *, count=450, fps=30):
    """Inclusive exact clock endpoints; latest saved state never lies in future."""
    times = [Fraction(float.fromhex(r["physical_time_s_hex"])) for r in rows]
    require(count == 450 and fps == 30 and times[0] == 0 and times[-1] > 0, "exact 15-second clock-zero profile required")
    ends = [Fraction(float.fromhex(e["clocks"]["end_s_hex"])) for e in events]
    step = (times[-1] - times[0]) / (count - 1)
    mapping = []
    for i in range(count):
        clock = times[0] + i * step
        index = 0 if i == 0 else bisect.bisect_right(times, clock) - 1
        event = min(bisect.bisect_right(ends, clock), len(events) - 1)
        mapping.append(dict(video_frame=i, video_time_s_exact=exact(Fraction(i, fps)),
            model_clock_s_exact=exact(clock), source_index=index,
            source_time_s_hex=rows[index]["physical_time_s_hex"], source_sha256=rows[index]["sha256"],
            event_id=events[event]["event_id"], final=i == count - 1))
    return mapping, step


def frame(root, row, mask, np):
    path = root / row["file"]
    require(sha(path) == row["sha256"], "saved surface frame changed")
    with np.load(path, allow_pickle=False) as payload:
        require(set(payload.files) == {"elevation_m", "water_depth_m"}, "unexpected saved fields")
        z, h = payload["elevation_m"], payload["water_depth_m"]
    require(z.dtype == np.float64 and h.dtype == np.float64 and z.shape == mask.shape and h.shape == mask.shape
        and np.isfinite(z).all() and np.isfinite(h).all() and not np.any(h < 0)
        and not np.any(h[~mask] != 0), "finite native float64 masked surface fields required")
    return z, h


def validate_existing(baseline, output, rows, fps, peak_index, bounds, refs):
    """Authenticate five prior media receipts, their successful decodes and PNGs.

    This reads only; it never regenerates, renames or deletes an existing file.
    All actual baseline/evidence payloads stay local and are externally hash-bound.
    """
    require(baseline.get("schema") == "masy.single_history_render_recovery_baseline.v1", "recovery baseline schema differs")
    for key, expected in (("previous_source", TASK / "render_history_02.py"),
            ("previous_plan", TASK / "plan_02_LOCAL_ONLY.json"),
            ("previous_stdout", TASK / "render.stdout_LOCAL_ONLY.log"),
            ("media_verification", TASK / "completed_five_media_verification_LOCAL_ONLY.json")):
        ref = baseline[key]
        require(ref["path"] == str(expected) and refs.get(ref["path"]) == ref["sha256"]
            and sha(ref["path"]) == ref["sha256"], "prior attempt source/evidence changed")
    require(baseline["previous_source"]["sha256"] == PREVIOUS_SOURCE_SHA
        and baseline["previous_plan"]["sha256"] == PREVIOUS_PLAN_SHA,
        "only the original approved source02/plan02 attempt can be recovered")
    log = Path(baseline["previous_stdout"]["path"])
    require(log.stat().st_size <= 1 << 20, "bounded prior stdout required")
    previous = [json.loads(line) for line in log.read_text().splitlines()]
    require(previous == baseline["receipts"] and len(previous) == 5, "exact five original completion receipt lines required")
    verification = read_json(baseline["media_verification"]["path"])
    require(verification.get("accepted_completed_movies") == 5 and verification.get("remaining_movie") == "constant_model_time"
        and verification.get("models_touched") is False and len(verification.get("reports", [])) == 5,
        "Root's full-decode verification of five completed movies required")
    for i, (old, report, label) in enumerate(zip(previous, verification["reports"], OLD_LABELS)):
        rate = Fraction(len(rows), 15) if i == 4 else Fraction(fps)
        require(set(old) == {"path", "sha256", "bytes", "frames", "fps_rational", "duration_s_exact", "uniform_model_time", "all_saved_states_shown"}
            and old["path"] == str(output / (PREFIX + label + ".mp4"))
            and type(old["frames"]) is int and old["frames"] == len(rows)
            and Fraction(old["fps_rational"]) == rate and Fraction(old["duration_s_exact"]) == Fraction(len(rows)) / rate
            and old["uniform_model_time"] is False and old["all_saved_states_shown"] is True,
            "prior completed movie identity/count/timing differs")
        require(all(report.get(k) == v for k, v in old.items()) and report.get("full_decode_exit_code") == 0
            and report.get("decoded_frames") == len(rows) and report.get("decode_stderr") == "", "prior movie did not fully decode")
        meta = report["metadata"]
        expected_shape = (1320, 720) if i >= 3 else (720, 820)
        require(meta["codec_name"] == "h264" and meta["pix_fmt"] == "yuv420p"
            and (meta["width"], meta["height"]) == expected_shape
            and int(meta["nb_frames"]) == len(rows) and Fraction(meta["avg_frame_rate"]) == rate
            and Fraction(meta["duration_ts"]) * Fraction(meta["time_base"]) == Fraction(len(rows)) / rate,
            "prior encoded media metadata differs")
    previews = baseline["previews"]
    require(len(previews) == 3 and [x["path"] for x in previews] ==
        [str(output / name) for name in ("initial.png", "peak_water.png", "final.png")], "original three PNG receipts required")
    for preview, index in zip(previews, (0, peak_index, len(rows) - 1)):
        require(set(preview) == {"path", "sha256", "bytes", "source_index", "physical_time_s_hex"}
            and preview["source_index"] == index and preview["physical_time_s_hex"] == rows[index]["physical_time_s_hex"],
            "original preview source clock differs")
    old_partial = baseline["partial"]
    require(set(old_partial) == {"path", "sha256", "bytes"} and old_partial["path"] == str(output / OLD_PARTIAL_NAME),
        "interrupted original partial identity differs")
    for ref in previous + previews + [old_partial]:
        path = Path(ref["path"])
        require(type(ref["bytes"]) is int and ref["bytes"] > 0 and refs.get(str(path)) == ref["sha256"]
            and not path.is_symlink() and path.is_file() and path.stat().st_size == ref["bytes"]
            and sha(path) == ref["sha256"], "existing movie/PNG/partial changed")
    require(baseline["bounds"] == bounds, "recovered colour scales differ from original native-history pass")
    require(len({x["path"] for x in previous + previews + [old_partial]}) == 9, "duplicate prior media receipt")
    return list(previous), list(previews)


def publish_no_overwrite(partial, destination):
    os.link(partial, destination)
    partial.unlink()


def main(argv=None):
    ap = argparse.ArgumentParser(allow_abbrev=False)
    ap.add_argument("--plan", required=True)
    ap.add_argument("--plan-sha256", required=True)
    args = ap.parse_args(argv)
    require(os.environ.get("CUDA_VISIBLE_DEVICES") == "" and all(os.environ.get(k) == "1"
        for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS")), "CPU-only single-thread renderer environment required")
    p, refs = load_plan(args.plan, args.plan_sha256)
    require(OUTPUT.is_dir() and not OUTPUT.is_symlink(), "existing approved movie output required")
    require(not any((OUTPUT / name).exists() or (OUTPUT / name).is_symlink()
        for name in (FINAL_NAME, RETRY_PARTIAL_NAME, "render_receipt.json", "render_receipt.retry02.partial.json")),
        "only the absent sixth movie may be recovered; no output overwrite")
    proof = read_json(p["proof"])
    receipt_paths = {str(GUARD), str(RUN / "model/result.json"), str(RUN / "launch.json"), str(RUN / "exit.json")}
    require(set(proof.get("receipts", {})) == receipt_paths and receipt_paths <= refs.keys(), "exact independent evidence census required")
    receipt_hashes = {path: sha(path) for path in sorted(receipt_paths)}
    native, guard = read_json(p["result"]), read_json(p["guard_exit"])
    completion(proof, guard, native, receipt_hashes=receipt_hashes, manifest_sha256=refs[str(HISTORY / "manifest.json")])
    require(not (RUN / "model/failure.json").exists(), "native failure evidence blocks rendering")
    spec = importlib.util.spec_from_file_location("tripled_movies_sealed_codec", p["codec"]["path"])
    codec = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(codec)
    root, manifest, rows, mask, initial = codec.open_history(p["history"])
    validate_rows(rows, native)
    import numpy as np
    require(manifest.get("origin") == "lower" and np.isfinite(initial).all() and mask.any(), "native orientation/initial reference differs")
    lo, hi, delta, water_max = math.inf, -math.inf, 1e-6, 1e-6
    peak_index, peak_volume = 0, -1.0
    for i, row in enumerate(rows):
        z, h = frame(root, row, mask, np)
        if i == 0:
            require(z.tobytes() == initial.tobytes(), "original initial reference differs from first saved surface")
        lo, hi = min(lo, float(z[mask].min())), max(hi, float(z[mask].max()))
        delta = max(delta, float(np.abs((z - initial)[mask]).max()) * 1000)
        water_max = max(water_max, float(h[mask].max()) * 1000)
        volume = float(h[mask].sum()) * manifest["dx_m"] ** 2
        if volume > peak_volume:
            peak_index, peak_volume = i, volume
    hi = max(hi, lo + 1e-6)
    bounds = dict(elevation_m=[lo, hi], delta_mm=[-delta, delta], water_mm=[0., water_max])
    mapping, step = uniform_mapping(rows, native["accepted_events"])
    baseline = read_json(p["recovery_baseline"])
    receipts, previews = validate_existing(baseline, OUTPUT, rows, p["fps"], peak_index, bounds, refs)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.animation import FFMpegWriter
    from matplotlib.colors import SymLogNorm
    from matplotlib.ticker import ScalarFormatter
    require(FFMpegWriter.isAvailable(), "ffmpeg unavailable")
    fields = dict(elevation=dict(title="Total elevation (m)", cmap="terrain", vmin=lo, vmax=hi),
        delta=dict(title="Change from initial surface (mm)", cmap="RdBu_r", vmin=-delta, vmax=delta),
        water=dict(title="Surface water depth (mm)", cmap="Blues", norm=SymLogNorm(linthresh=.01, vmin=0., vmax=water_max)))
    jobs = [(('elevation', 'delta', 'water'), 'triptych_15s_constant_model_time', True)]
    for names, label, uniform in jobs:
        fig, axes = plt.subplots(1, len(names), figsize=(13.2, 7.2) if len(names) > 1 else (7.2, 8.2),
            squeeze=False, layout="constrained")
        artists = []
        extent = [0, mask.shape[1] * manifest["dx_m"], 0, mask.shape[0] * manifest["dx_m"]]
        for ax, name in zip(axes[0], names):
            kw = dict(fields[name]); title = kw.pop("title")
            ax.set_facecolor("#e9e9e9")
            artist = ax.imshow(np.ma.array(np.zeros(mask.shape), mask=~mask), origin="lower",
                extent=extent, interpolation="nearest", **kw)
            artists.append((name, artist)); ax.set(title=title, xlabel="Model X (m)", ylabel="Model Y (m)")
            cb = fig.colorbar(artist, ax=ax, shrink=.8)
            if name != "water":
                cb.formatter = ScalarFormatter(useOffset=False); cb.update_ticks()
        title = fig.suptitle("Wind-water-wind-water, tripled rainfall | water_2 / recession\n"
            "Model clock 99.99999 h (999999.999 s) | saved surface 999999.999 s", fontsize=12)
        note = "Constant model-time rate; snapshots may repeat or be omitted, and saved fields are held." if uniform else "All saved snapshots; equal playback per state, variable model-time increments."
        fig.supxlabel(note + "\nNo surface interpolation. Delta from initial surface; water symlog, linear below 0.01 mm.", fontsize=8)
        fig.canvas.draw(); fig.set_layout_engine("none")
        sequence = mapping if uniform else [dict(source_index=i, model_clock_s_exact=exact(Fraction(float.fromhex(row["physical_time_s_hex"]))),
            event_id=row["event_id"], final=i == len(rows) - 1) for i, row in enumerate(rows)]
        fps = Fraction(30) if uniform else Fraction(len(rows), 15) if "15s" in label else Fraction(p["fps"])
        path = OUTPUT / ("wind_water_wind_water_" + label + ".mp4")
        partial = OUTPUT / RETRY_PARTIAL_NAME
        writer = FFMpegWriter(fps=fps, codec="libx264", bitrate=3000,
            extra_args=["-pix_fmt", "yuv420p", "-threads", "1", "-movflags", "+faststart"])
        cached = None
        with writer.saving(fig, str(partial), dpi=100):
            for video_index, item in enumerate(sequence):
                i = item["source_index"]; row = rows[i]
                if cached != i:
                    z, h = frame(root, row, mask, np)
                    values = dict(elevation=z, delta=(z - initial) * 1000, water=h * 1000)
                    for name, artist in artists:
                        artist.set_data(np.ma.array(values[name], mask=~mask))
                    cached = i
                clock = float(Fraction(item["model_clock_s_exact"]))
                phase = "final" if item["final"] else row["phase"]
                event = event_label(item["event_id"], phase)
                saved_event = event_label(row["event_id"], row["phase"])
                if uniform:
                    text = (f"Wind-water-wind-water, tripled rainfall | model event {event}\n"
                        f"Model clock {clock / 3600:.5f} h ({clock:.3f} s) | saved {saved_event}/{row['phase']} at {row['physical_time_s']:.3f} s")
                else:
                    text = (f"Wind-water-wind-water, tripled rainfall | {event} / saved {phase}\n"
                        f"Model clock {clock / 3600:.5f} h ({clock:.3f} s) | saved surface {row['physical_time_s']:.3f} s")
                title.set_text(text)
                writer.grab_frame()
        plt.close(fig)
        receipts.append(dict(path=str(path), sha256=sha(partial), bytes=partial.stat().st_size,
            frames=len(sequence), fps_rational=exact(fps), duration_s_exact=exact(Fraction(len(sequence)) / fps),
            uniform_model_time=uniform, all_saved_states_shown=not uniform))
        print(json.dumps(receipts[-1]), flush=True)
    _, final_refs = load_plan(args.plan, args.plan_sha256)
    prior_movies, prior_previews = validate_existing(baseline, OUTPUT, rows, p["fps"], peak_index, bounds, final_refs)
    require(receipts[:5] == prior_movies and previews == prior_previews and len(receipts) == 6
        and len({x["path"] for x in receipts}) == 6, "aggregate must preserve exact five old plus one new movie once")
    for row in rows:
        require(sha(root / row["file"]) == row["sha256"], "source history changed during rendering")
    require(not (RUN / "model/failure.json").exists(), "native failure evidence appeared")
    # Atomic no-overwrite publication only after all source and existing-output rechecks.
    publish_no_overwrite(partial, path)
    report = dict(complete=True, cpu_only=True, physics_executed=False, physical_fields_interpolated=False,
        source_history=str(HISTORY), source_history_manifest_sha256=refs[str(HISTORY / "manifest.json")],
        frame_count=len(rows), bounds=bounds, initial_reference_preserved=True, source_history_unchanged=True,
        peak_surface_water_volume_m3=peak_volume, peak_water_frame_index=peak_index,
        uniform_timing=dict(frames=450, fps=30, duration_s=15, model_step_s_exact=exact(step),
            model_seconds_per_video_second_exact=exact(step * 30), final_frame_hold_video_s_exact="1/30",
            source_selection="latest saved snapshot at or before exact target clock; original initial endpoint",
            source_frames_used=len({x["source_index"] for x in mapping}),
            source_frames_omitted=len(rows) - len({x["source_index"] for x in mapping}),
            repeated_video_frames=len(mapping) - len({x["source_index"] for x in mapping}),
            mapping=mapping), receipts=receipts, previews=previews, plan_sha256=args.plan_sha256,
        render_source_sha256=sha(__file__), python=sys.version, numpy=np.__version__, matplotlib=matplotlib.__version__,
        recovery=dict(completed_old_movies_preserved=5, new_movies_rendered=1, original_previews_preserved=True,
            previous_stdout=baseline["previous_stdout"], previous_source=baseline["previous_source"],
            previous_plan=baseline["previous_plan"], media_verification=baseline["media_verification"],
            original_interrupted_partial_preserved=baseline["partial"]))
    receipt_temp = OUTPUT / "render_receipt.retry02.partial.json"
    with receipt_temp.open("x") as handle:
        json.dump(report, handle, indent=2, allow_nan=False); handle.write("\n"); handle.flush(); os.fsync(handle.fileno())
    publish_no_overwrite(receipt_temp, OUTPUT / "render_receipt.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
