"""Bounded CPU-only verification of this task's six finished diagnostic movies.

Read only native history/media. Write one fresh task-local verification receipt.
No model imports, GPU/context creation, signals or model/guard process access.
"""
from pathlib import Path
from fractions import Fraction
import hashlib
import json
import os
import subprocess
import sys

TASK = Path(__file__).resolve().parent
OUTPUT = TASK.parent.parent / "tripled_rain_pair_20261207/null_1080/movies_01_LOCAL_ONLY"
LABELS = ("total_elevation", "delta_elevation", "water_depth", "triptych",
          "triptych_15s_all_saved_states", "triptych_15s_constant_model_time")


def require(value, why):
    if not value:
        raise ValueError(why)


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def check_metadata(receipt, meta):
    require(meta.get("codec_name") == "h264" and meta.get("pix_fmt") == "yuv420p",
            "expected ordinary H264/yuv420p diagnostic movie")
    require(int(meta["width"]) > 0 and int(meta["height"]) > 0, "nonempty movie geometry")
    require(int(meta["nb_frames"]) == receipt["frames"], "encoded frame census differs")
    require(Fraction(meta["avg_frame_rate"]) == Fraction(receipt["fps_rational"]), "movie rate differs")
    require(Fraction(meta["duration_ts"]) * Fraction(meta["time_base"]) ==
            Fraction(receipt["duration_s_exact"]), "movie tick duration differs")


def main():
    require(os.environ.get("CUDA_VISIBLE_DEVICES") == "" and
            all(os.environ.get(k) == "1" for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS")),
            "CPU-only single-thread verification environment required")
    exit_record = json.loads((TASK / "render_exit_LOCAL_ONLY.json").read_text())
    require(type(exit_record.get("exit_code")) is int and exit_record["exit_code"] == 0 and
            exit_record.get("reaped") is True and exit_record.get("termination_reason") is None,
            "actual renderer exit0 and genuine wait required")
    receipt_path = OUTPUT / "render_receipt.json"
    report = json.loads(receipt_path.read_text())
    require(report.get("complete") is True and report.get("source_history_unchanged") is True and
            report.get("frame_count") == 220 and report.get("physics_executed") is False and
            report.get("physical_fields_interpolated") is False, "complete exact-history rendering required")
    wanted = [str(OUTPUT / ("null_water_null_water_" + label + ".mp4")) for label in LABELS]
    require([row["path"] for row in report["receipts"]] == wanted, "exact six-movie output census")
    require(len(report["previews"]) == 3 and
            {Path(row["path"]).name for row in report["previews"]} == {"initial.png", "peak_water.png", "final.png"},
            "three representative native-state previews required")
    for preview in report["previews"]:
        path = Path(preview["path"])
        require(path.parent == OUTPUT and not path.is_symlink() and
                digest(path) == preview["sha256"] and path.stat().st_size == preview["bytes"],
                "preview hash/size/path differs")
    results = []
    for i, row in enumerate(report["receipts"]):
        path = Path(row["path"])
        before = digest(path)
        require(not path.is_symlink() and before == row["sha256"] and path.stat().st_size == row["bytes"],
                "published movie hash/size differs")
        expected_frames = 450 if i == 5 else 220
        expected_fps = Fraction(30) if i == 5 else Fraction(44, 3) if i == 4 else Fraction(6)
        require(row["frames"] == expected_frames and Fraction(row["fps_rational"]) == expected_fps,
                "requested output frame/rate profile differs")
        probe = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
            "stream=codec_name,pix_fmt,width,height,avg_frame_rate,nb_frames,duration_ts,time_base",
            "-of", "json", str(path)], capture_output=True, timeout=30, check=True)
        streams = json.loads(probe.stdout)["streams"]
        require(len(streams) == 1, "one primary diagnostic video stream required")
        meta = streams[0]
        check_metadata(row, meta)
        decoded = subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-threads", "1", "-i", str(path),
            "-map", "0:v:0", "-threads", "1", "-f", "null", "-", "-progress", "pipe:1", "-nostats"],
            capture_output=True, timeout=180)
        progress = decoded.stdout.decode("utf-8", "replace").splitlines()
        frames = [int(line.split("=", 1)[1]) for line in progress if line.startswith("frame=")]
        require(decoded.returncode == 0 and decoded.stderr == b"" and frames and frames[-1] == row["frames"],
                "full movie CPU decode failed or dropped frames")
        endpoint_hashes = []
        for n in (0, row["frames"] - 1):
            endpoint = subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-threads", "1", "-i", str(path),
                "-vf", "select=eq(n\\," + str(n) + ")", "-vsync", "0", "-frames:v", "1", "-threads", "1",
                "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1"], capture_output=True, timeout=180, check=True)
            require(len(endpoint.stdout) == meta["width"] * meta["height"] * 3 and endpoint.stderr == b"",
                    "endpoint decode shape differs")
            endpoint_hashes.append(hashlib.sha256(endpoint.stdout).hexdigest())
        require(endpoint_hashes[0] != endpoint_hashes[1], "initial/final annotated frames are identical")
        require(digest(path) == before, "movie changed during verification")
        results.append(dict(**row, metadata=meta, full_decode_exit_code=decoded.returncode,
            decoded_frames=frames[-1], decoded_first_last_rgb_sha256=endpoint_hashes))
        print(json.dumps(dict(movie=path.name, verified=True, frames=frames[-1])), flush=True)
    verification = dict(verified=True, cpu_only=True, model_actions=0, render_receipt_sha256=digest(receipt_path),
        movies=results, previews=report["previews"], exact_tick_durations=True,
        all_frames_decoded=True, annotated_endpoints_differ=True)
    with (TASK / "media_verification_LOCAL_ONLY.json").open("x") as handle:
        json.dump(verification, handle, indent=2, allow_nan=False)
        handle.write("\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
