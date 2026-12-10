"""CPU display of one authenticated complete native diagnostic history.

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
TASKS = TASK.parent.parent
RUN = TASKS / "tripled_rain_pair_20261207/null_1080/full_01_LOCAL_ONLY"
HISTORY = RUN / "model/surface_history_LOCAL_ONLY"
OUTPUT = RUN.parent / "movies_01_LOCAL_ONLY"
PROOF = TASKS / "tripled_pair_comparison_20261210/completion_verified_LOCAL_ONLY.json"
GUARD = TASKS / "null_successor_telemetry_20261209/guard_exit_LOCAL_ONLY.json"
EVENTS = ["wind_1", "water_1", "wind_2", "water_2"]
LOCK_SHA = "47fc50b75dee91e479dee6cbaf6f0051876ca05fb817c409a8608b6a4f16d2c1"
INPUT_SHA = "73474c490e48bdb2ea96ab370c6a90717f1e7c467972651c66c000f424f5badf"
HOLDER_SHA = "e95e4c2acdb5885ca6a0f04cf39b223eff51747dc5e1ca3fd0b4962ff83de552"
CODEC_SHA = "6c64a07c597624e53babf120fe935ae2c2af4033d0b89b295b4aab60ec0ee08a"
PROFILE = "masy.paired_terrain_runner.current_20261203.cuda.v1"
MAX_JSON = 64 << 20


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
    require(set(p) == {"schema", "history", "output", "proof", "guard_exit", "result", "codec", "fps", "references"}
        and p["schema"] == "masy.single_complete_history_render_plan.v1", "render plan schema/keys differ")
    require(type(p["fps"]) is int and 1 <= p["fps"] <= 30, "bounded ordinary fps required")
    require((p["history"], p["output"], p["proof"], p["guard_exit"], p["result"]) ==
        tuple(map(str, (HISTORY, OUTPUT, PROOF, GUARD, RUN / "model/result.json"))), "only the authorized complete null1080 history/output")
    require(type(p["references"]) is list and 1 <= len(p["references"]) <= 32, "bounded source/evidence census required")
    refs = {}
    for row in p["references"]:
        require(set(row) == {"path", "sha256"} and type(row["path"]) is str
            and str(Path(row["path"]).resolve()) == row["path"], "canonical reference required")
        require(row["path"] not in refs and sha(row["path"]) == row["sha256"], "changed or duplicate render reference")
        refs[row["path"]] = row["sha256"]
    required = {str(Path(__file__).resolve()), p["proof"], p["guard_exit"], p["result"], p["codec"]["path"]}
    required.update(str(HISTORY / name) for name in ("manifest.json", "index.jsonl", "static.npz"))
    require(required <= refs.keys() and p["codec"]["sha256"] == CODEC_SHA
        and refs[p["codec"]["path"]] == CODEC_SHA, "complete pinned sources/evidence/codec required")
    return p, refs


def completion(proof, guard, native, *, receipt_hashes, manifest_sha256):
    """Pure metadata gate; Root independently verified fresh-parent Popen completion."""
    require(proof.get("completion_verified") is True and proof.get("genuine_parent_wait") is True
        and proof.get("run_dir") == str(RUN), "independently verified null1080 completion proof required")
    require((proof.get("lock_sha256"), proof.get("inputs_sha256"), proof.get("initial_holder_digest_sha256")) ==
        (LOCK_SHA, INPUT_SHA, HOLDER_SHA), "completion proof source/input/initial holder differs")
    require(proof.get("receipts") == receipt_hashes, "native/guard/original wait evidence changed after independent verification")
    require(all(guard.get(k) is True for k in ("success", "complete", "physical_completion_claimed", "sources_unchanged_at_exit"))
        and type(guard.get("model_exit_code")) is int and guard["model_exit_code"] == 0
        and guard.get("violations") == [] and guard.get("errors") == [] and guard.get("pause") is None
        and guard.get("hold_error") is False and guard.get("held_at_exit") is False
        and guard.get("reaping", {}).get("verified") is True
        and guard["reaping"].get("method") == "supervisor_popen_wait"
        and type(guard["reaping"].get("exit_code")) is int and guard["reaping"]["exit_code"] == 0
        and guard["reaping"].get("model_process_absent_after") is True, "effective guard completion/reaping required")
    require(all(native.get(k) is True for k in ("complete", "physical_complete", "movie_history_complete", "prefix_accounting_complete"))
        and native.get("profile") == PROFILE and native.get("scenario_kind") == "null"
        and native.get("plants") is False and "verification_failure" not in native
        and native.get("source_lock", {}).get("lock_sha256") == LOCK_SHA
        and native.get("input_manifest_sha256") == INPUT_SHA
        and native.get("initial_full_holder_digest", {}).get("sha256") == HOLDER_SHA
        and native.get("sediment_budget", {}).get("closes_within_native_bounds") is True,
        "exact accepted full native run required")
    require(native.get("movie_history", {}).get("manifest_sha256") == manifest_sha256
        and native["movie_history"].get("complete") is True, "native result does not bind the complete saved history")


def validate_rows(rows, native):
    require(len(rows) == 220 and rows[0]["phase"] == "initial" and rows[-1]["phase"] == "final"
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
    """Display null periods accurately; native IDs remain in clocks/provenance."""
    if event_id in ("wind_1", "wind_2"):
        return "null_" + event_id[-1] + " (zero wind)"
    return event_id or ("final landscape" if phase == "final" else "initial landscape")


def phase_label(phase, event_id):
    if event_id in ("wind_1", "wind_2") and phase.startswith("wind"):
        return "null" + phase[len("wind"):]
    return phase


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


def main(argv=None):
    ap = argparse.ArgumentParser(allow_abbrev=False)
    ap.add_argument("--plan", required=True)
    ap.add_argument("--plan-sha256", required=True)
    args = ap.parse_args(argv)
    require(os.environ.get("CUDA_VISIBLE_DEVICES") == "" and all(os.environ.get(k) == "1"
        for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS")), "CPU-only single-thread renderer environment required")
    p, refs = load_plan(args.plan, args.plan_sha256)
    require(not OUTPUT.exists() and not OUTPUT.is_symlink() and OUTPUT.parent.is_dir(), "fresh movie output only")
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
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.animation import FFMpegWriter
    from matplotlib.colors import SymLogNorm
    from matplotlib.ticker import ScalarFormatter
    require(FFMpegWriter.isAvailable(), "ffmpeg unavailable")
    OUTPUT.mkdir(mode=0o700)
    fields = dict(elevation=dict(title="Total elevation (m)", cmap="terrain", vmin=lo, vmax=hi),
        delta=dict(title="Change from initial surface (mm)", cmap="RdBu_r", vmin=-delta, vmax=delta),
        water=dict(title="Surface water depth (mm)", cmap="Blues", norm=SymLogNorm(linthresh=.01, vmin=0., vmax=water_max)))
    jobs = [(('elevation',), 'total_elevation', False), (('delta',), 'delta_elevation', False),
        (('water',), 'water_depth', False), (('elevation', 'delta', 'water'), 'triptych', False),
        (('elevation', 'delta', 'water'), 'triptych_15s_all_saved_states', False),
        (('elevation', 'delta', 'water'), 'triptych_15s_constant_model_time', True)]
    receipts, previews = [], []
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
        title = fig.suptitle("Null-water-null-water, tripled rainfall | water_2 / recession\n"
            "Model clock 99.99999 h (999999.999 s) | saved surface 999999.999 s", fontsize=12)
        note = "Constant model-time rate; snapshots may repeat or be omitted, and saved fields are held." if uniform else "All saved snapshots; equal playback per state, variable model-time increments."
        fig.supxlabel(note + "\nNo surface interpolation. Delta from initial surface; water symlog, linear below 0.01 mm.", fontsize=8)
        fig.canvas.draw(); fig.set_layout_engine("none")
        sequence = mapping if uniform else [dict(source_index=i, model_clock_s_exact=exact(Fraction(float.fromhex(row["physical_time_s_hex"]))),
            event_id=row["event_id"], final=i == len(rows) - 1) for i, row in enumerate(rows)]
        fps = Fraction(30) if uniform else Fraction(len(rows), 15) if "15s" in label else Fraction(p["fps"])
        path = OUTPUT / ("null_water_null_water_" + label + ".mp4")
        partial = path.with_suffix(".partial.mp4")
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
                    text = (f"Null-water-null-water, tripled rainfall | model event {event}\n"
                        f"Model clock {clock / 3600:.5f} h ({clock:.3f} s) | saved {saved_event}/{phase_label(row['phase'], row['event_id'])} at {row['physical_time_s']:.3f} s")
                else:
                    text = (f"Null-water-null-water, tripled rainfall | {event} / saved {phase_label(phase, row['event_id'])}\n"
                        f"Model clock {clock / 3600:.5f} h ({clock:.3f} s) | saved surface {row['physical_time_s']:.3f} s")
                title.set_text(text)
                writer.grab_frame()
                if label == "triptych" and i in (0, peak_index, len(rows) - 1):
                    tag = "initial" if i == 0 else "final" if i == len(rows) - 1 else "peak_water"
                    preview = OUTPUT / (tag + ".png")
                    fig.savefig(preview, dpi=130)
                    previews.append(dict(path=str(preview), sha256=sha(preview), bytes=preview.stat().st_size,
                        source_index=i, physical_time_s_hex=row["physical_time_s_hex"]))
        plt.close(fig)
        os.link(partial, path)  # publish without overwriting any existing final movie
        partial.unlink()
        receipts.append(dict(path=str(path), sha256=sha(path), bytes=path.stat().st_size,
            frames=len(sequence), fps_rational=exact(fps), duration_s_exact=exact(Fraction(len(sequence)) / fps),
            uniform_model_time=uniform, all_saved_states_shown=not uniform))
        print(json.dumps(receipts[-1]), flush=True)
    load_plan(args.plan, args.plan_sha256)
    for row in rows:
        require(sha(root / row["file"]) == row["sha256"], "source history changed during rendering")
    require(not (RUN / "model/failure.json").exists(), "native failure evidence appeared")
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
        render_source_sha256=sha(__file__), python=sys.version, numpy=np.__version__, matplotlib=matplotlib.__version__)
    with (OUTPUT / "render_receipt.json").open("x") as handle:
        json.dump(report, handle, indent=2, allow_nan=False); handle.write("\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
