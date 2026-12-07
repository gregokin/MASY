"""Per-event wall supervision for one bounded four-event native model process.

    python -B supervisor.py --mode attach|spawn --config <JSON>

Only supervision changes. The native model keeps its PID, address space, GPU
context, physics, inputs and source. This module never restarts, checkpoints,
attaches a debugger to, or writes into the model; it reads process and file
METADATA only (never NPZ/array payloads) and sends exactly two signals:
SIGSTOP and SIGCONT. It never sends SIGTERM/SIGKILL to the model or old
controller. A timed-out monitoring helper may be killed and reaped separately.

A limit or guard PAUSES the authenticated model process group and keeps this
supervisor alive as a holder. A held model is incomplete, never a success.
Standard library only. See POLICY.md.
"""
from __future__ import annotations

import argparse
import collections
import datetime
import errno
import hashlib
import json
import os
import re
import resource
import shutil
import signal
import stat
import subprocess
import sys
import time

SCHEMA_CONFIG = "masy.per_event_supervision.config.v1"
SCHEMA_ARM = "masy.per_event_supervision.arm.v1"
SCHEMA_STATE = "masy.per_event_supervision.state.v1"
SCHEMA_EXIT = "masy.per_event_supervision.exit.v1"

EVENT_IDS = ("wind_1", "water_1", "wind_2", "water_2")
PRODUCTION_POLICY = dict(event_wall_s=144000, aggregate_cpu_soft_s=576000, aggregate_cpu_hard_s=576010,
                         rss_limit_bytes=6 << 30, driver_device_limit_mib=11136, per_log_limit_bytes=4 << 20)
FILE_LIMIT_BYTES = 2 << 30
NOFILE_LIMIT = 2048
CORE_LIMIT = 0
CPU_MARGIN_S = 600
GPU_IDLE_MAX_MIB = 64
GPU_QUERY_TIMEOUT_S = 10
GPU_CLEANUP_TIMEOUT_S = 2
NVIDIA_SMI = "/usr/lib/wsl/lib/nvidia-smi"
_PENDING_PROBES = []
MIN_FREE_BYTES = 8 << 30
MAX_SOURCE_BYTES = 4 << 20
MAX_SMALL_JSON_BYTES = 1 << 20
MAX_INDEX_BYTES = 8 << 20
MAX_RESULT_BYTES = 64 << 20
GPU_UUID_ALLOWLIST = ("GPU-5c8bd3d4-2885-82c6-a0f0-ad2b7f87b871", "GPU-b02858c1-29c3-9ea9-33b1-831c33f8cf75")
INTERPRETER_ALLOWLIST = ("/home/okin/MAPLE/.venv/bin/python", "/home/okin/MAPLE/.venv-cupy/bin/python")
FIXTURE_UUID_PREFIX = "FIXTURE-"
FRAME_NAME_KEYS = ("file", "filename", "frame_file", "frame", "name", "path")
CPU_PENDING = "cpu_admin_adjustment_pending"
CPU_AGGREGATE = "aggregate_cpu_limit"
CACHE_DIRS = ("home", "tmp", "cache/cupy", "cache/cuda", "cache/numba", "cache/matplotlib")

SELF_PATH = os.path.realpath(__file__)
CLK_TCK = os.sysconf("SC_CLK_TCK")
_HEX = re.compile(r"[0-9a-f]{64}\Z")
_DIGITS = re.compile(r"[0-9]{1,20}\Z")

_COMMON_KEYS = ("schema", "mode", "run_dir", "event_ids", "event_wall_s", "aggregate_cpu_soft_s",
                "aggregate_cpu_hard_s", "gpu_uuid", "rss_limit_bytes", "driver_device_limit_mib",
                "per_log_limit_bytes", "expected_sha256", "expected_model_entry", "state_path", "exit_path")
_ATTACH_KEYS = ("model_pid", "model_start_ticks", "old_parent_pid", "old_parent_start_ticks", "arm_path")
_SPAWN_KEYS = ("command", "environment")


class Refusal(Exception):
    """Nothing was signalled and no ownership was taken."""


class MetadataError(Exception):
    """A metadata read was unusable; prior clock state is retained."""


# --- small pure helpers ----------------------------------------------------------------------------

def utc_now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def iso_from_epoch(epoch):
    return datetime.datetime.fromtimestamp(float(epoch), datetime.timezone.utc).isoformat()


def epoch_from_iso(text):
    if type(text) is not str:
        raise ValueError("an ISO-8601 UTC timestamp string is required")
    value = datetime.datetime.fromisoformat(text)
    if value.tzinfo is None:
        raise ValueError("timestamp must carry an explicit UTC offset")
    return value.timestamp()


ProcStat = collections.namedtuple("ProcStat", "pid state ppid pgrp session utime_ticks stime_ticks start_ticks")


def parse_proc_stat(raw):
    """Parse /proc/<pid>/stat bytes or text. The comm field may contain anything."""
    text = raw.decode("latin-1") if isinstance(raw, bytes) else raw
    head, tail = text.rsplit(")", 1)
    f = tail.split()
    return ProcStat(int(head.split("(", 1)[0]), f[0], int(f[1]), int(f[2]), int(f[3]), int(f[11]), int(f[12]), f[19])


def read_proc_stat(pid):
    """Metadata only. None when the PID does not exist."""
    try:
        with open(f"/proc/{int(pid)}/stat", "rb") as stream:
            return parse_proc_stat(stream.read(4096))
    except (FileNotFoundError, ProcessLookupError):
        return None


def model_identity_mismatches(st, *, pid, start_ticks, parent_pid=None):
    """Why ``st`` is not the owned model: own session and group leader, exact start, exact parent."""
    if st is None:
        return ["model process is absent"]
    out = []
    if st.pid != pid:
        out.append("model PID differs")
    if start_ticks is not None and st.start_ticks != start_ticks:
        out.append("model start ticks differ")
    if st.pgrp != pid:
        out.append("model is not its own process-group leader")
    if st.session != pid:
        out.append("model is not its own session leader")
    if parent_pid is not None and st.ppid != parent_pid:
        out.append("model parent PID differs")
    return out


def cpu_decision(used_s, soft, hard, requested_soft, requested_hard, margin_s):
    """Pure CPU-limit view. ``soft``/``hard`` are kernel values, None meaning unlimited."""
    meets = (soft is None or soft >= requested_soft) and (hard is None or hard >= requested_hard)
    effective = min(v for v in (soft, hard, requested_soft) if v is not None)
    remaining = effective - used_s
    action = None
    if remaining <= margin_s:
        action = CPU_AGGREGATE if meets else CPU_PENDING
    return dict(used_s=round(float(used_s), 2), kernel_soft_s=soft, kernel_hard_s=hard,
                requested_soft_s=requested_soft, requested_hard_s=requested_hard, effective_limit_s=effective,
                remaining_s=round(float(remaining), 2), kernel_limits_meet_request=meets,
                cpu_admin_adjustment_pending=not meets, action=action)


def validate_arm(doc, template):
    """Every identity must match exactly, with ``allow_handoff`` literally true."""
    if type(doc) is not dict:
        return ["arm document is not a JSON object"]
    if set(doc) != set(template):
        return ["arm keys must be exactly " + ",".join(sorted(template))]
    return [f"arm field {k} differs" for k in sorted(template)
            if type(doc[k]) is not type(template[k]) or doc[k] != template[k]]


GpuReading = collections.namedtuple("GpuReading", "uuid memory_used_mib utilization_pct raw")


def parse_gpu_csv(text, uuid):
    rows = [line for line in text.splitlines() if line.strip()]
    if len(rows) != 1:
        raise ValueError("exactly one selected-GPU row is required")
    cells = [c.strip() for c in rows[0].split(",")]
    if len(cells) != 3 or cells[0] != uuid or not cells[1].isdigit():
        raise ValueError("selected-GPU row is malformed or names another device")
    return GpuReading(cells[0], int(cells[1]), int(cells[2]) if cells[2].isdigit() else None, text[:2000])


def bounded_probe_output(command, timeout_s=GPU_QUERY_TIMEOUT_S, cleanup_s=GPU_CLEANUP_TIMEOUT_S):
    """No untimed wait, including a driver helper stuck in kernel state D.

    At most one unreaped probe is retained. Its poll is nonblocking and no new
    probe is spawned until it can be reaped. This helper never targets a model.
    """
    for previous in list(_PENDING_PROBES):
        if previous.poll() is None:
            raise RuntimeError(f"previous driver helper {previous.pid} still pending; no new query launched")
        for stream in (previous.stdout, previous.stderr):
            if stream is not None:
                stream.close()
        _PENDING_PROBES.remove(previous)
    proc = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE, text=True)
    try:
        out, err = proc.communicate(timeout=timeout_s)
    except subprocess.TimeoutExpired:
        try:
            proc.kill()  # ONLY the Popen-owned telemetry helper, never a model
        except ProcessLookupError:
            pass
        try:
            proc.communicate(timeout=cleanup_s)
        except subprocess.TimeoutExpired:
            _PENDING_PROBES.append(proc)
        raise RuntimeError(f"driver query exceeded {timeout_s}s plus bounded cleanup {cleanup_s}s") from None
    if proc.returncode:
        raise RuntimeError("nvidia-smi exited %d: %s" % (proc.returncode, (out + err)[:300]))
    return out


def nvidia_smi_probe(uuid):
    """The actual selected-UUID driver query. The only probe production ever uses."""
    out = bounded_probe_output([NVIDIA_SMI, "--query-gpu=uuid,memory.used,utilization.gpu",
                                "--format=csv,noheader,nounits", "--id=" + uuid])
    return parse_gpu_csv(out, uuid)


# --- bounded file handling -------------------------------------------------------------------------

def read_bounded(path, cap):
    """One regular non-symlink file under a byte cap."""
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC)
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise OSError(errno.EINVAL, "not a regular file", path)
        if st.st_size > cap:
            raise OSError(errno.EFBIG, "file exceeds its read cap", path)
        parts, n = [], 0
        while True:
            data = os.read(fd, min(1 << 20, cap + 1 - n))
            if not data:
                break
            n += len(data)
            if n > cap:
                raise OSError(errno.EFBIG, "file grew beyond its read cap", path)
            parts.append(data)
        return b"".join(parts)
    finally:
        os.close(fd)


def sha256_file(path, cap=MAX_SOURCE_BYTES):
    return hashlib.sha256(read_bounded(path, cap)).hexdigest()


def _dump(value):
    return (json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()


def write_atomic(path, value, *, sync=False):
    tmp = f"{path}.tmp.{os.getpid()}"
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC | os.O_NOFOLLOW | os.O_CLOEXEC, 0o600)
    try:
        os.write(fd, _dump(value))
        if sync:
            os.fsync(fd)
    finally:
        os.close(fd)
    os.replace(tmp, path)


def write_exclusive(path, value):
    """Atomic AND exclusive: complete content appears at ``path`` or FileExistsError is raised."""
    tmp = f"{path}.new.{os.getpid()}"
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | os.O_CLOEXEC, 0o600)
    try:
        try:
            os.write(fd, _dump(value))
            os.fsync(fd)
        finally:
            os.close(fd)
        os.link(tmp, path)
    finally:
        os.unlink(tmp)


# --- model metadata (never array payloads) -----------------------------------------------------------

def parse_progress(raw, event_ids):
    """Authoritative accepted prefix from progress.json bytes, plus a few scalar counters."""
    try:
        doc = json.loads(raw)
    except ValueError:
        raise MetadataError("progress.json is not complete JSON") from None
    rows = doc.get("accepted_events") if type(doc) is dict else None
    if type(rows) is not list:
        raise MetadataError("progress.json has no accepted_events list")
    ids = []
    for row in rows:
        if type(row) is not dict or type(row.get("event_id")) is not str:
            raise MetadataError("an accepted event has no event_id")
        ids.append(row["event_id"])
    if len(ids) > len(event_ids) or tuple(ids) != tuple(event_ids[:len(ids)]):
        raise MetadataError("accepted_events is not an ordered prefix of the scheduled events")
    counters = doc.get("counters") if type(doc.get("counters")) is dict else {}
    native = dict(stage=doc.get("stage") if type(doc.get("stage")) is str else None,
                  active_event=doc.get("active_event") if type(doc.get("active_event")) is str else None,
                  counters={k: v for k, v in list(counters.items())[:32] if type(k) is str and type(v) is int},
                  complete=doc.get("complete") is True)
    return ids, native


def parse_history_index(raw):
    """Complete JSON-object lines only. Returns (entries, invalid_complete_lines, incomplete_tail_bytes)."""
    end = raw.rfind(b"\n")
    complete = raw[:end + 1] if end >= 0 else b""
    entries, invalid = [], 0
    for line in complete.split(b"\n"):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except ValueError:
            invalid += 1
            continue
        if type(row) is dict:
            entries.append(row)
        else:
            invalid += 1
    return entries, invalid, len(raw) - len(complete)


def _safe_frame_name(name):
    parts = name.split("/")
    return (0 < len(name) <= 255 and "\0" not in name and "\\" not in name and not name.startswith("/")
            and all(p not in ("", ".", "..") for p in parts))


def boundary_frame_names(entries, event_ids):
    """First emitted ``phase == 'boundary'`` frame filename of each scheduled event."""
    out = {}
    for row in entries:
        meta = row.get("metadata") if type(row.get("metadata")) is dict else {}
        phase = row["phase"] if "phase" in row else meta.get("phase")
        event_id = row["event_id"] if "event_id" in row else meta.get("event_id")
        if phase != "boundary" or type(event_id) is not str or event_id not in event_ids or event_id in out:
            continue
        name = next((row[k] for k in FRAME_NAME_KEYS if type(row.get(k)) is str), None)
        if name is not None and _safe_frame_name(name):
            out[event_id] = name
    return out


class RunMetadata:
    """Reads model/progress.json and the history index; stats boundary frame files only."""

    def __init__(self, run_dir, event_ids):
        self.event_ids = tuple(event_ids)
        self.progress_path = os.path.join(run_dir, "model", "progress.json")
        self.history_dir = os.path.join(run_dir, "model", "surface_history_LOCAL_ONLY")
        self.index_path = os.path.join(self.history_dir, "index.jsonl")
        self.native = None
        self.names = {}
        self.index_facts = dict(entries=0, invalid_lines=0, incomplete_tail_bytes=0)

    def poll(self):
        """Returns (accepted_ids_or_None, {event_id: boundary mtime epoch}, errors)."""
        errors, accepted = [], None
        try:
            accepted, self.native = parse_progress(read_bounded(self.progress_path, MAX_SMALL_JSON_BYTES),
                                                   self.event_ids)
        except (OSError, MetadataError) as exc:
            errors.append("progress: " + str(exc)[:200])
        try:
            entries, invalid, tail = parse_history_index(read_bounded(self.index_path, MAX_INDEX_BYTES))
            self.index_facts = dict(entries=len(entries), invalid_lines=invalid, incomplete_tail_bytes=tail)
            for event_id, name in boundary_frame_names(entries, self.event_ids).items():
                self.names.setdefault(event_id, name)
        except OSError as exc:
            errors.append("history index: " + str(exc)[:200])
        mtimes = {}
        for event_id, name in self.names.items():
            try:
                st = os.lstat(os.path.join(self.history_dir, name))
                if stat.S_ISREG(st.st_mode):
                    mtimes[event_id] = st.st_mtime_ns / 1e9
                else:
                    errors.append("boundary frame is not a regular file: " + event_id)
            except OSError as exc:
                errors.append(f"boundary frame stat {event_id}: {str(exc)[:120]}")
        return accepted, mtimes, errors


class EventClock:
    """Per-event wall clock. Pure: every time is passed in.

    Event 0 starts at the original launch ``utc_start``. Event i>0 starts at the
    boundary-frame mtime of ACCEPTED event i-1. A start is latched once and never
    moves; an unreadable or inconsistent observation retains the prior clock, so
    no start or deadline is ever invented. After a start is known, active time
    advances on the monotonic clock from the observation anchor. Journaled pauses
    are excluded from active elapsed time. With every event accepted, finalization
    stays charged to the last event until ``freeze``.
    """

    def __init__(self, event_ids, wall_s, launch_start_epoch):
        self.event_ids = tuple(event_ids)
        self.n = len(self.event_ids)
        self.wall_s = float(wall_s)
        self.starts = [float(launch_start_epoch)] + [None] * (self.n - 1)
        self.boundary = [None] * self.n
        self.lag_s = [None] * self.n
        self.live = [False] * self.n
        self.accepted = 0
        self.accepted_known = False
        self.index = 0
        self.anchor = None
        self.pauses = []
        self.flags = set()
        self.frozen_mono = None

    def observe(self, accepted_ids, boundary_mtimes, now_wall, now_mono):
        """``accepted_ids`` None means the read failed: retain everything."""
        if self.anchor is None:
            self.anchor = (float(now_wall), float(now_mono))
            self.lag_s[0] = max(0.0, now_wall - self.starts[0])
        first = not self.accepted_known
        if accepted_ids is not None:
            ids = tuple(accepted_ids)
            if len(ids) > self.n or ids != self.event_ids[:len(ids)]:
                self.flags.add("accepted_not_ordered_prefix_ignored")
            elif len(ids) < self.accepted:
                self.flags.add("accepted_rollback_ignored")
            else:
                self.accepted, self.accepted_known = len(ids), True
        boundary_mtimes = boundary_mtimes or {}
        for i in range(self.n):
            seen = boundary_mtimes.get(self.event_ids[i])
            if self.boundary[i] is not None:
                if seen is not None and seen != self.boundary[i]:
                    self.flags.add("boundary_mtime_changed_first_value_kept")
                continue
            if seen is None or (i > 0 and self.boundary[i - 1] is None):
                break
            if seen < (self.starts[0] if i == 0 else self.boundary[i - 1]):
                self.flags.add("boundary_mtime_precedes_event_start_ignored")
                break
            self.boundary[i] = float(seen)
        target = min(self.accepted, self.n - 1)
        while self.index < target and self.boundary[self.index] is not None:
            self.index += 1
            self.starts[self.index] = self.boundary[self.index - 1]
            self.anchor = (float(now_wall), float(now_mono))
            lag = now_wall - self.starts[self.index]
            if lag < 0:
                self.flags.add("boundary_mtime_in_future_lag_clamped")
            self.lag_s[self.index] = max(0.0, lag)
            self.live[self.index] = not first

    @property
    def resolved(self):
        return self.accepted_known and self.index == min(self.accepted, self.n - 1)

    @property
    def current_event_id(self):
        return self.event_ids[self.index]

    def _start_mono(self):
        anchor_wall, anchor_mono = self.anchor
        return anchor_mono - max(0.0, anchor_wall - self.starts[self.index])

    def elapsed(self, now_mono):
        """Active (pause-excluded) wall seconds charged to the current event."""
        if self.anchor is None:
            return 0.0
        if self.frozen_mono is not None:
            now_mono = min(now_mono, self.frozen_mono)
        start = self._start_mono()
        excluded = 0.0
        for p in self.pauses:
            a, b = max(p["start_mono"], start), min(now_mono if p["end_mono"] is None else p["end_mono"], now_mono)
            excluded += max(0.0, b - a)
        return max(0.0, now_mono - start) - excluded

    def expired(self, now_mono):
        return self.elapsed(now_mono) > self.wall_s

    def pause(self, now_wall, now_mono, reason):
        if not self.pauses or self.pauses[-1]["end_mono"] is not None:
            self.pauses.append(dict(reason=reason, start_mono=float(now_mono), end_mono=None,
                                    start_wall=float(now_wall), end_wall=None, event_id=self.current_event_id))

    def resume(self, now_wall, now_mono):
        if self.pauses and self.pauses[-1]["end_mono"] is None:
            self.pauses[-1].update(end_mono=float(now_mono), end_wall=float(now_wall))

    def freeze(self, now_mono):
        if self.frozen_mono is None:
            self.frozen_mono = float(now_mono)

    def snapshot(self, now_wall, now_mono):
        paused = bool(self.pauses) and self.pauses[-1]["end_mono"] is None
        elapsed = self.elapsed(now_mono)
        remaining = self.wall_s - elapsed
        completed = []
        for i in range(self.n):
            if self.boundary[i] is None or i >= self.accepted or self.starts[i] is None:
                break
            excluded = sum(max(0.0, min(now_wall if p["end_wall"] is None else p["end_wall"], self.boundary[i])
                               - max(p["start_wall"], self.starts[i])) for p in self.pauses)
            completed.append(dict(event_id=self.event_ids[i], start_utc=iso_from_epoch(self.starts[i]),
                                  boundary_frame_mtime_utc=iso_from_epoch(self.boundary[i]),
                                  wall_interval_s=round(self.boundary[i] - self.starts[i], 3),
                                  paused_excluded_s=round(excluded, 3),
                                  active_wall_s=round(self.boundary[i] - self.starts[i] - excluded, 3),
                                  start_source="launch_utc_start" if i == 0 else "prior_accepted_boundary_frame_mtime"))
        return dict(
            event_ids=list(self.event_ids), event_wall_s=self.wall_s,
            accepted_prefix=list(self.event_ids[:self.accepted]), accepted_prefix_known=self.accepted_known,
            resolved=self.resolved, current_index=self.index, current_event_id=self.current_event_id,
            current_start_epoch=self.starts[self.index], current_start_utc=iso_from_epoch(self.starts[self.index]),
            current_start_source="launch_utc_start" if self.index == 0 else "prior_accepted_boundary_frame_mtime",
            current_start_observed_live=self.live[self.index], observation_lag_s=self.lag_s[self.index],
            elapsed_active_s=round(elapsed, 3), remaining_s=round(remaining, 3), expired=elapsed > self.wall_s,
            deadline_utc=None if paused or self.frozen_mono is not None else iso_from_epoch(now_wall + remaining),
            paused=paused, frozen_at_process_exit=self.frozen_mono is not None,
            finalization_charged_to_last_event=self.accepted == self.n,
            completed=completed, flags=sorted(self.flags),
            pauses=[dict(reason=p["reason"], event_id=p["event_id"], start_utc=iso_from_epoch(p["start_wall"]),
                         end_utc=None if p["end_wall"] is None else iso_from_epoch(p["end_wall"]),
                         duration_s=round((now_mono if p["end_mono"] is None else p["end_mono"]) - p["start_mono"], 3))
                    for p in self.pauses[-32:]], pause_count=len(self.pauses))


# --- configuration -----------------------------------------------------------------------------------

class FixtureOverrides:
    """CPU-fixture-only timing overrides. A Python object: it cannot be expressed in a JSON config,
    the CLI never constructs one, and it only admits ``FIXTURE-`` device names, never a real GPU UUID."""

    def __init__(self, *, event_wall_s, aggregate_cpu_soft_s, aggregate_cpu_hard_s, cpu_margin_s, interpreters,
                 poll_s=0.2, gpu_interval_s=0.5, source_interval_s=1.0, exit_wait_s=30.0, min_free_bytes=1 << 20):
        self.policy = dict(PRODUCTION_POLICY, event_wall_s=event_wall_s, aggregate_cpu_soft_s=aggregate_cpu_soft_s,
                           aggregate_cpu_hard_s=aggregate_cpu_hard_s)
        self.cpu_margin_s = cpu_margin_s
        self.interpreters = tuple(interpreters)
        self.poll_s = min(float(poll_s), 1.0)
        self.gpu_interval_s = gpu_interval_s
        self.source_interval_s = source_interval_s
        self.exit_wait_s = exit_wait_s
        self.min_free_bytes = min_free_bytes


class Config:
    pass


def _path(value, name):
    if type(value) is not str or "\0" in value or not os.path.isabs(value) or os.path.normpath(value) != value:
        raise Refusal(f"{name} must be a canonical absolute path")
    return value


def _inside(path, directory):
    return path == directory or path.startswith(directory + os.sep)


def _private_dir(directory, name):
    try:
        st = os.stat(directory)
    except OSError:
        raise Refusal(f"{name} directory does not exist") from None
    if (not stat.S_ISDIR(st.st_mode) or os.path.realpath(directory) != directory or st.st_uid != os.geteuid()
            or st.st_mode & 0o022):
        raise Refusal(f"{name} directory must be a canonical own directory not writable by group/other")


def build_config(doc, mode, *, fixture=None, config_path=None, config_sha256=None):
    """Strictly validate an explicit configuration. Production values are fixed constants."""
    if mode not in ("attach", "spawn"):
        raise Refusal("mode must be attach or spawn")
    if fixture is not None and type(fixture) is not FixtureOverrides:
        raise Refusal("fixture overrides must be the explicit FixtureOverrides object")
    if type(doc) is not dict:
        raise Refusal("configuration must be a JSON object")
    keys = set(_COMMON_KEYS) | set(_ATTACH_KEYS if mode == "attach" else _SPAWN_KEYS)
    if set(doc) != keys:
        raise Refusal("configuration keys must be exactly the declared set; missing=%s unexpected=%s"
                      % (sorted(keys - set(doc)), sorted(set(doc) - keys)))
    if doc["schema"] != SCHEMA_CONFIG or doc["mode"] != mode:
        raise Refusal("configuration schema/mode differ from the invocation")
    policy = PRODUCTION_POLICY if fixture is None else fixture.policy
    for key, value in policy.items():
        if type(doc[key]) is not int or doc[key] != value:
            raise Refusal(f"{key} must be the explicit integer {value}")
    if doc["event_ids"] != list(EVENT_IDS):
        raise Refusal("event_ids must be exactly wind_1, water_1, wind_2, water_2 in order")
    uuid = doc["gpu_uuid"]
    if type(uuid) is not str or (uuid not in GPU_UUID_ALLOWLIST if fixture is None
                                 else not uuid.startswith(FIXTURE_UUID_PREFIX)):
        raise Refusal("gpu_uuid is not an admitted device for this configuration kind")
    c = Config()
    c.mode, c.fixture, c.config_path, c.config_sha256 = mode, fixture, config_path, config_sha256
    c.policy = dict(policy)
    c.event_ids = EVENT_IDS
    c.event_wall_s, c.cpu_soft_s, c.cpu_hard_s = (policy["event_wall_s"], policy["aggregate_cpu_soft_s"],
                                                  policy["aggregate_cpu_hard_s"])
    if not 0 < c.cpu_soft_s < c.cpu_hard_s:
        raise Refusal("aggregate CPU soft limit must be positive and below the hard limit")
    c.rss_limit_bytes, c.device_limit_mib, c.log_limit_bytes = (policy["rss_limit_bytes"],
        policy["driver_device_limit_mib"], policy["per_log_limit_bytes"])
    c.gpu_uuid = uuid
    c.cpu_margin_s = CPU_MARGIN_S if fixture is None else fixture.cpu_margin_s
    c.poll_s = 1.0 if fixture is None else fixture.poll_s
    c.gpu_interval_s = 2.0 if fixture is None else fixture.gpu_interval_s
    c.source_interval_s = 30.0 if fixture is None else fixture.source_interval_s
    c.exit_wait_s = 300.0 if fixture is None else fixture.exit_wait_s
    c.min_free_bytes = MIN_FREE_BYTES if fixture is None else fixture.min_free_bytes
    c.interpreters = INTERPRETER_ALLOWLIST if fixture is None else fixture.interpreters
    c.run_dir = _path(doc["run_dir"], "run_dir")
    if mode == "attach":
        if not os.path.isdir(c.run_dir) or os.path.realpath(c.run_dir) != c.run_dir:
            raise Refusal("attach run_dir must be an existing canonical directory")
    else:
        parent = os.path.dirname(c.run_dir)
        if os.path.lexists(c.run_dir) or not os.path.isdir(parent) or os.path.realpath(parent) != parent:
            raise Refusal("spawn run_dir must be new inside an existing canonical directory")
    expected = doc["expected_sha256"]
    if type(expected) is not dict or not 0 < len(expected) <= 64 or SELF_PATH not in expected:
        raise Refusal("expected_sha256 must map 1..64 paths to SHA-256 and include this supervisor source")
    for path, digest in expected.items():
        _path(path, "expected_sha256 path")
        if type(digest) is not str or _HEX.fullmatch(digest) is None:
            raise Refusal("expected_sha256 values must be lowercase SHA-256")
    c.expected_sha256 = dict(expected)
    entry = doc["expected_model_entry"]
    if type(entry) is not str or not 0 < len(entry) <= 200 or not entry.isascii() or "\0" in entry:
        raise Refusal("expected_model_entry must be a short non-empty ASCII substring")
    c.entry = entry
    names = ("state_path", "exit_path") + (("arm_path",) if mode == "attach" else ())
    paths = [_path(doc[name], name) for name in names]
    if len(set(paths)) != len(paths):
        raise Refusal("state/exit/arm paths must be distinct")
    for name, path in zip(names, paths):
        if _inside(path, c.run_dir):
            raise Refusal(f"{name} must be outside the run directory")
        _private_dir(os.path.dirname(path), name)
        setattr(c, name, path)
    if mode == "attach":
        for key in ("model_pid", "old_parent_pid"):
            if type(doc[key]) is not int or doc[key] <= 1 or doc[key] == os.getpid():
                raise Refusal(f"{key} must be an explicit foreign PID")
        for key in ("model_start_ticks", "old_parent_start_ticks"):
            if type(doc[key]) is not str or _DIGITS.fullmatch(doc[key]) is None:
                raise Refusal(f"{key} must be the decimal start-ticks string")
        if doc["model_pid"] == doc["old_parent_pid"]:
            raise Refusal("model and old parent PIDs must differ")
        c.model_pid, c.model_start = doc["model_pid"], doc["model_start_ticks"]
        c.parent_pid, c.parent_start = doc["old_parent_pid"], doc["old_parent_start_ticks"]
    else:
        command, environment = doc["command"], doc["environment"]
        if (type(command) is not list or not 2 <= len(command) <= 256 or any(type(v) is not str or "\0" in v for v in command)
                or not any("{run}" in v for v in command)):
            raise Refusal("command must be the selected descriptor's string array containing {run}")
        if command[0] not in c.interpreters:
            raise Refusal("command interpreter is not on the allowlist")
        if entry not in "\0".join(command):
            raise Refusal("command does not contain the expected model entry")
        if (type(environment) is not dict or len(environment) > 64
                or any(type(k) is not str or type(v) is not str or "\0" in k + v or "=" in k for k, v in environment.items())):
            raise Refusal("environment must be an explicit string dictionary")
        c.command, c.environment = list(command), dict(environment)
    return c


def load_config(path, mode):
    try:
        raw = read_bounded(path, MAX_SMALL_JSON_BYTES)
        doc = json.loads(raw)
    except (OSError, ValueError) as exc:
        raise Refusal("configuration unreadable: " + str(exc)[:200]) from None
    return build_config(doc, mode, config_path=os.path.realpath(path), config_sha256=hashlib.sha256(raw).hexdigest())


def _rlimit(pair):
    return [None if v == resource.RLIM_INFINITY else int(v) for v in pair]


# --- supervisor --------------------------------------------------------------------------------------

class Supervisor:
    """Phases: init -> shadow -> handoff_pending -> owner -> finishing -> done (attach);
    init -> owner -> done (spawn). ``pause`` is orthogonal: a held model stays owned."""

    def __init__(self, config, *, gpu_probe=None, install_signal_handlers=False):
        if type(config) is not Config:
            raise Refusal("a validated configuration is required")
        if config.fixture is None:
            if gpu_probe not in (None, nvidia_smi_probe):
                raise Refusal("a production configuration always uses the actual nvidia-smi probe")
            gpu_probe = nvidia_smi_probe
        elif gpu_probe is None or gpu_probe is nvidia_smi_probe:
            raise Refusal("a fixture configuration requires an explicitly injected probe")
        self.cfg, self.gpu_probe = config, gpu_probe
        self.install_handlers = install_signal_handlers
        self.phase, self.status, self.outcome, self.exit_code = "init", "init", None, 2
        self.own_pid, self.own_start = os.getpid(), read_proc_stat(os.getpid()).start_ticks
        self.model_pid = getattr(config, "model_pid", None)
        self.model_start = getattr(config, "model_start", None)
        self.parent_pid = getattr(config, "parent_pid", None)
        self.parent_start = getattr(config, "parent_start", None)
        self.child = None
        self.clock = self.meta = None
        self.pause, self.pause_history = None, []
        self.violations, self.errors, self.error_counts = [], [], {}
        self.hold_error = False
        self.signal_journal, self.signal_count = [], 0
        self.stop_signal, self.stop_handled = None, False
        self.state_created = False
        self.seq = 0
        self.ready, self.blockers, self.arm_problems, self.post_handoff_pauses = False, [], [], []
        self.handoff, self.fin = None, None
        self.parent_lost = False
        self.exit_seen = 0
        self.source_expect = dict(config.expected_sha256)
        if config.config_path and config.config_sha256:
            self.source_expect[config.config_path] = config.config_sha256
        self.source_last, self.gpu_last = None, None
        self.resources = dict(rss_bytes=None, peak_rss_bytes=0, gpu=None, peak_driver_device_bytes=0, logs=None,
                              cpu=None, observed_rlimits=None)
        self.cpu_limit_history = []
        self.meta_errors = []
        self.launch = self.launch_sha256 = None
        self.launch_epoch = None
        self.started_mono = time.monotonic()
        self.last_announced = None
        self.reaping = None

    # -- public -------------------------------------------------------------------------------------
    def request_stop(self, signum):
        """Signal-handler body: only records. An owner then pauses and holds; a shadow just leaves."""
        if self.stop_signal is None:
            self.stop_signal = int(signum)

    def run(self):
        previous = {}
        if self.install_handlers:
            for sig in (signal.SIGTERM, signal.SIGHUP, signal.SIGINT):
                previous[sig] = signal.signal(sig, lambda s, f: self.request_stop(s))
        try:
            try:
                self._startup()
            except Exception as exc:  # noqa: BLE001
                if self.child is None and self.phase in ("init", "shadow"):
                    return self._refuse(f"{type(exc).__name__}: {exc}")
                self._tick_failed(exc)
            while self.phase != "done":
                try:
                    self._tick()
                except Refusal as exc:
                    if self.phase == "shadow":
                        self._refuse(str(exc))
                    else:
                        self._tick_failed(exc)
                except Exception as exc:  # noqa: BLE001 - an owner preserves memory, it never exits or orphans
                    self._tick_failed(exc)
                if self.phase != "done":
                    self._sleep()
            return self.exit_code
        finally:
            for sig, handler in previous.items():
                signal.signal(sig, handler)

    # -- bookkeeping --------------------------------------------------------------------------------
    def _error(self, kind, detail=""):
        self.error_counts[kind] = self.error_counts.get(kind, 0) + 1
        if self.error_counts[kind] == 1 and len(self.errors) < 64:
            self.errors.append(dict(kind=kind, detail=str(detail)[:400], utc=utc_now()))

    def _hold_error(self, kind, detail=""):
        self.hold_error = True
        self._error(kind, detail)

    def _violation(self, reason, detail=""):
        if len(self.violations) < 64 and all(v["reason"] != reason for v in self.violations):
            self.violations.append(dict(reason=reason, detail=str(detail)[:300], utc=utc_now()))

    def _journal(self, entry):
        if not self.state_created:
            return
        try:
            fd = os.open(self.cfg.state_path + ".journal.jsonl",
                         os.O_WRONLY | os.O_CREAT | os.O_APPEND | os.O_NOFOLLOW | os.O_CLOEXEC, 0o600)
            try:
                os.write(fd, (json.dumps(entry, sort_keys=True) + "\n").encode())
            finally:
                os.close(fd)
        except OSError as exc:
            self._error("journal_write_failed", exc)

    def _announce(self):
        if self.status != self.last_announced:
            self.last_announced = self.status
            try:
                print(json.dumps(dict(utc=utc_now(), phase=self.phase, status=self.status, model_pid=self.model_pid)),
                      flush=True)
            except Exception:  # noqa: BLE001 - a closed stdout never affects supervision
                pass

    def _sleep(self):
        poll = min(self.cfg.poll_s, 1.0)
        if self.child is not None and self.child.returncode is None:
            try:
                self.child.wait(timeout=poll)
            except subprocess.TimeoutExpired:
                pass
        else:
            time.sleep(poll)

    # -- the only signal path -----------------------------------------------------------------------
    def _signal(self, target, sig, purpose):
        if sig not in (signal.SIGSTOP, signal.SIGCONT):
            raise AssertionError("only SIGSTOP and SIGCONT exist in this supervisor")
        if target == "model_group":
            pid = self.model_pid
            os.killpg(pid, sig)
        elif target == "old_parent" and self.cfg.mode == "attach":
            pid = self.parent_pid
            os.kill(pid, sig)
        else:
            raise AssertionError("unknown signal target")
        entry = dict(kind="signal", utc=utc_now(), target=target, pid=pid, signal=signal.Signals(sig).name,
                     purpose=purpose)
        self.signal_count += 1
        if len(self.signal_journal) < 256:
            self.signal_journal.append(entry)
        self._journal(entry)

    def _await_state(self, pid, start_ticks, wanted, timeout_s):
        until = time.monotonic() + timeout_s
        while True:
            st = read_proc_stat(pid)
            if st is not None and (start_ticks is None or st.start_ticks == start_ticks) and st.state == wanted:
                return True
            if time.monotonic() >= until:
                return False
            time.sleep(0.05)

    def _signal_auth(self, require_parent=True):
        """Fresh authentication immediately before any model-group signal."""
        st = read_proc_stat(self.model_pid)
        if self.cfg.mode == "spawn":
            if self.child is None or self.child.returncode is not None:
                return ["spawned model is not an unreaped child of this supervisor"]
            parent = self.own_pid
        else:
            parent = self.parent_pid if require_parent and not self.parent_lost else None
        out = model_identity_mismatches(st, pid=self.model_pid, start_ticks=self.model_start, parent_pid=parent)
        if st is not None and st.state == "Z":
            out.append("model is a zombie")
        try:
            if os.stat(f"/proc/{self.model_pid}").st_uid != os.geteuid():
                out.append("model is owned by another user")
        except OSError:
            out.append("model process is absent")
        return out

    def _pause_model(self, reason, detail="", *, auto_resume=False, require_parent=True):
        """SIGSTOP the authenticated model group. Never terminates. Returns True when held."""
        if self.pause is not None:
            p = self.pause
            if reason != p["reason"] and reason not in p["additional_reasons"]:
                if len(p["additional_reasons"]) < 16:
                    p["additional_reasons"].append(reason)
                p["auto_resume"] = False
                self._violation(reason, detail)
            return True
        mismatches = self._signal_auth(require_parent)
        if mismatches:
            self._hold_error("pause_refused_model_unauthenticated", f"{reason}: " + "; ".join(mismatches))
            return False
        try:
            self._signal("model_group", signal.SIGSTOP, "pause:" + reason)
        except OSError as exc:
            self._hold_error("pause_signal_failed", f"{reason}: {exc}")
            return False
        self.pause = dict(reason=reason, detail=str(detail)[:300], auto_resume=bool(auto_resume), utc=utc_now(),
                          additional_reasons=[], stop_confirmed=False,
                          cpu_admin_adjustment_pending=reason == CPU_PENDING,
                          resume_policy=("automatic only after kernel CPU soft/hard limits meet the requested "
                                         "aggregate and every other check passes") if auto_resume else
                                        "none; held for a future explicit user instruction")
        if self.clock is not None:
            self.clock.pause(time.time(), time.monotonic(), reason)
        if not auto_resume:
            self._violation(reason, detail)
        self.pause["stop_confirmed"] = self._await_state(self.model_pid, self.model_start, "T", 2.0)
        self._journal(dict(kind="pause", **self.pause))
        return True

    def _resume_cpu_pause(self):
        mismatches = self._signal_auth()
        if mismatches:
            self._hold_error("resume_refused_model_unauthenticated", "; ".join(mismatches))
            return
        self._signal("model_group", signal.SIGCONT, "resume:" + CPU_PENDING + "_satisfied")
        self.clock.resume(time.time(), time.monotonic())
        done = dict(self.pause, resumed_utc=utc_now(), cpu_at_resume=self.resources["cpu"])
        if len(self.pause_history) < 64:
            self.pause_history.append(done)
        self._journal(dict(kind="resume", **done))
        self.pause = None

    # -- guards -------------------------------------------------------------------------------------
    def _g_rss(self, trig):
        try:
            with open(f"/proc/{self.model_pid}/status", "rb") as stream:
                lines = stream.read(16384).decode("latin-1").splitlines()
            rss = int(next(x for x in lines if x.startswith("VmRSS:")).split()[1]) * 1024
        except (FileNotFoundError, ProcessLookupError, StopIteration):
            return
        self.resources["rss_bytes"] = rss
        self.resources["peak_rss_bytes"] = max(self.resources["peak_rss_bytes"], rss)
        if rss > self.cfg.rss_limit_bytes:
            trig.append(("polled_rss_limit", f"{rss} bytes"))

    def _g_logs(self, trig):
        sizes = {name: os.stat(os.path.join(self.cfg.run_dir, name)).st_size
                 for name in ("stdout_LOCAL_ONLY.log", "stderr_LOCAL_ONLY.log")}
        self.resources["logs"] = sizes
        if max(sizes.values()) > self.cfg.log_limit_bytes:
            trig.append(("log_limit", json.dumps(sizes, sort_keys=True)))

    def _g_gpu(self, trig, force=False):
        now = time.monotonic()
        if not force and self.gpu_last is not None and now - self.gpu_last < self.cfg.gpu_interval_s:
            return
        self.gpu_last = now
        try:
            reading = self.gpu_probe(self.cfg.gpu_uuid)
            if (type(reading) is not GpuReading or reading.uuid != self.cfg.gpu_uuid
                    or type(reading.memory_used_mib) is not int):
                raise RuntimeError("probe did not return the selected device")
        except Exception as exc:  # noqa: BLE001
            self.resources["gpu"] = dict(ok=False, utc=utc_now(), error=f"{type(exc).__name__}: {exc}"[:300])
            trig.append(("device_monitor_unavailable", f"{type(exc).__name__}: {exc}"[:200]))
            return
        used = reading.memory_used_mib * 1048576
        self.resources["peak_driver_device_bytes"] = max(self.resources["peak_driver_device_bytes"], used)
        self.resources["gpu"] = dict(ok=True, utc=utc_now(), uuid=reading.uuid, memory_used_mib=reading.memory_used_mib,
                                     utilization_pct=reading.utilization_pct)
        if reading.memory_used_mib > self.cfg.device_limit_mib:
            trig.append(("driver_device_limit", f"{reading.memory_used_mib} MiB"))

    def _g_cpu(self, trig, st):
        soft, hard = _rlimit(resource.prlimit(self.model_pid, resource.RLIMIT_CPU))
        used = (st.utime_ticks + st.stime_ticks) / CLK_TCK
        view = cpu_decision(used, soft, hard, self.cfg.cpu_soft_s, self.cfg.cpu_hard_s, self.cfg.cpu_margin_s)
        view["margin_s"] = self.cfg.cpu_margin_s
        self.resources["cpu"] = view
        if not self.cpu_limit_history or self.cpu_limit_history[-1]["soft_hard_s"] != [soft, hard]:
            if len(self.cpu_limit_history) < 32:
                self.cpu_limit_history.append(dict(utc=utc_now(), soft_hard_s=[soft, hard], cpu_used_s=view["used_s"]))
        if view["action"]:
            trig.append((view["action"], f"used {view['used_s']}s, effective limit {view['effective_limit_s']}s"))

    def _g_source(self, trig, force=False):
        now = time.monotonic()
        if not force and self.source_last is not None and now - self.source_last < self.cfg.source_interval_s:
            return
        self.source_last = now
        for path, digest in self.source_expect.items():
            try:
                actual = sha256_file(path)
            except OSError as exc:
                actual = "unreadable: " + str(exc)[:100]
            if actual != digest:
                trig.append(("source_changed", path))
                return

    def _g_clock(self, trig):
        accepted, mtimes, errors = self.meta.poll()
        self.meta_errors = errors[:8]
        now_mono = time.monotonic()
        self.clock.observe(accepted, mtimes, time.time(), now_mono)
        if self.clock.expired(now_mono):
            trig.append(("event_wall_limit", self.clock.current_event_id))
        # Observations may skip a boundary. Advancing to the next event cannot
        # waive an already completed event's allowance.
        for event in self.clock.snapshot(time.time(), now_mono)["completed"]:
            if event["active_wall_s"] > self.cfg.event_wall_s:
                trig.append(("event_wall_limit", event["event_id"]))

    def _evaluate(self, st):
        trig = []
        for name, fn in (("rss", self._g_rss), ("logs", self._g_logs), ("gpu", self._g_gpu),
                         ("cpu", lambda t: self._g_cpu(t, st)), ("source", self._g_source), ("clock", self._g_clock)):
            try:
                fn(trig)
            except Exception as exc:  # noqa: BLE001 - a failed monitor is itself a guard trigger
                trig.append(("monitor_exception", f"{name}:{type(exc).__name__}:{exc}"[:240]))
        return trig

    def _owner_guards(self, st):
        was_paused = self.pause is not None
        # Preserve RAM before any driver subprocess or other fallible monitor.
        # Merely evaluating CPU first is insufficient if all actions are delayed
        # until after a slow GPU query.
        urgent = []
        try:
            self._g_cpu(urgent, st)
        except Exception as exc:
            urgent.append(("monitor_exception", f"cpu:{type(exc).__name__}:{exc}"[:240]))
        for reason, detail in urgent:
            self._pause_model(reason, detail, auto_resume=reason == CPU_PENDING)
        if self.stop_signal is not None and not self.stop_handled:
            self.stop_handled = self._pause_model("supervisor_" + signal.Signals(self.stop_signal).name,
                              "supervisor was signalled; model memory preserved, supervisor remains holder")
        trig = self._evaluate(st)
        for reason, detail in trig:
            self._pause_model(reason, detail, auto_resume=reason == CPU_PENDING)
        if self.stop_signal is not None and not self.stop_handled:
            self.stop_handled = self._pause_model("supervisor_" + signal.Signals(self.stop_signal).name,
                              "supervisor was signalled; model memory preserved, supervisor remains holder")
        p = self.pause
        if (p is not None and not trig and p["reason"] == CPU_PENDING and p["auto_resume"]
                and not p["additional_reasons"] and not self.violations and not self.hold_error
                and self.stop_signal is None and not self.parent_lost and self.clock.resolved
                and self.resources["cpu"] is not None and self.resources["cpu"]["kernel_limits_meet_request"]
                and self.resources["cpu"]["remaining_s"] > self.cfg.cpu_margin_s):
            fresh = []
            self._g_gpu(fresh, force=True)
            self._g_source(fresh, force=True)
            for reason, detail in fresh:
                self._pause_model(reason, detail)
            if not fresh:
                self._resume_cpu_pause()
        if was_paused and self.pause is not None:
            now = read_proc_stat(self.model_pid)
            if now is not None and now.start_ticks == self.model_start and now.state not in ("T", "Z"):
                # Something else continued a held model: no unauthorized extension.
                self._error("held_model_found_running_restopped", now.state)
                if not self._signal_auth():
                    self._signal("model_group", signal.SIGSTOP, "reassert_hold:" + self.pause["reason"])

    def _tick_failed(self, exc):
        detail = f"{type(exc).__name__}: {exc}"[:300]
        self._error("supervisor_exception", detail)
        if self.phase in ("owner", "handoff_pending"):
            try:
                self._pause_model("monitor_exception", detail)
            except Exception as inner:  # noqa: BLE001
                self._hold_error("pause_after_exception_failed", f"{type(inner).__name__}: {inner}")
        elif self.phase == "shadow":
            self.ready, self.blockers = False, ["supervisor_exception: " + detail]
        try:
            self._publish()
        except Exception:  # noqa: BLE001 - keep holding even when the state file cannot be written
            pass

    # -- startup ------------------------------------------------------------------------------------
    def _startup(self):
        c = self.cfg
        if c.fixture is None:
            _private_dir(os.path.dirname(SELF_PATH), "supervisor source")
        if os.path.lexists(c.exit_path):
            raise Refusal("exit_path already exists; receipts are never overwritten")
        try:
            write_exclusive(c.state_path, dict(schema=SCHEMA_STATE, phase="init", status="init", utc=utc_now(),
                                               supervisor=dict(pid=self.own_pid, start_ticks=self.own_start)))
        except FileExistsError:
            raise Refusal("state_path already exists; another supervisor may own this run") from None
        self.state_created = True
        for path, digest in self.source_expect.items():
            if sha256_file(path) != digest:
                raise Refusal("expected source/control hash differs: " + path)
        if c.mode == "attach":
            self._startup_attach()
        else:
            self._startup_spawn()

    def _startup_attach(self):
        c = self.cfg
        launch_path = os.path.join(c.run_dir, "launch.json")
        raw = read_bounded(launch_path, MAX_SMALL_JSON_BYTES)
        launch = json.loads(raw)
        if (type(launch) is not dict or launch.get("pid") != c.model_pid
                or str(launch.get("start_ticks")) != c.model_start or launch.get("physical_uuid") != c.gpu_uuid):
            raise Refusal("original launch receipt does not name this model PID/start/GPU")
        self.launch_epoch = epoch_from_iso(launch.get("utc_start"))
        self.launch, self.launch_sha256 = launch, hashlib.sha256(raw).hexdigest()
        if os.path.lexists(os.path.join(c.run_dir, "exit.json")):
            raise Refusal("the original exit receipt already exists")
        old_sources = launch.get("source_sha256")
        if type(old_sources) is not dict:
            raise Refusal("original launch receipt has no source receipt")
        additions = {launch_path: self.launch_sha256}
        for path, digest in old_sources.items():
            if type(path) is str and os.path.isabs(path) and os.path.normpath(path) == path:
                additions[path] = digest
        if len(additions) > 64:
            raise Refusal("original source receipt is implausibly large")
        for path, digest in additions.items():
            if self.source_expect.setdefault(path, digest) != digest:
                raise Refusal("expected hash conflicts with the original source receipt: " + path)
            if sha256_file(path) != digest:
                raise Refusal("a file of the original source receipt changed: " + path)
        st = read_proc_stat(self.model_pid)
        mismatches = self._attach_mismatches(st)
        if mismatches:
            raise Refusal("attach identity mismatch: " + "; ".join(mismatches))
        self.clock = EventClock(c.event_ids, c.event_wall_s, self.launch_epoch)
        self.meta = RunMetadata(c.run_dir, c.event_ids)
        self.phase = "shadow"

    def _attach_mismatches(self, st):
        """Model PID+start, exact old parent PID+start, own session/group, entry point, same user."""
        out = model_identity_mismatches(st, pid=self.model_pid, start_ticks=self.model_start, parent_pid=self.parent_pid)
        if st is not None and st.state == "Z":
            out.append("model is a zombie")
        parent = read_proc_stat(self.parent_pid)
        if parent is None or parent.start_ticks != self.parent_start or parent.state == "Z":
            out.append("old parent PID/start does not match a live process")
        try:
            with open(f"/proc/{self.model_pid}/cmdline", "rb") as stream:
                if self.cfg.entry.encode() not in stream.read(1 << 20):
                    out.append("model command line lacks the expected entry")
            for pid in (self.model_pid, self.parent_pid):
                if os.stat(f"/proc/{pid}").st_uid != os.geteuid():
                    out.append(f"process {pid} is owned by another user")
        except OSError:
            out.append("process metadata disappeared during authentication")
        return out

    def _startup_spawn(self):
        c, run = self.cfg, self.cfg.run_dir
        os.mkdir(run)
        for name in CACHE_DIRS:
            os.makedirs(os.path.join(run, name), exist_ok=True)
        availability = os.path.join(run, "availability_LOCAL_ONLY.txt")
        try:
            reading = self.gpu_probe(c.gpu_uuid)
        except Exception as exc:  # noqa: BLE001
            with open(availability, "x") as stream:
                stream.write(f"{type(exc).__name__}: {exc}"[:2000] + "\n")
            raise Refusal("selected GPU could not be probed; no run launched") from None
        with open(availability, "x") as stream:
            stream.write(str(reading.raw)[:2000])
        if (type(reading) is not GpuReading or reading.uuid != c.gpu_uuid or type(reading.memory_used_mib) is not int
                or reading.memory_used_mib >= GPU_IDLE_MAX_MIB or reading.utilization_pct != 0):
            raise Refusal("selected GPU newly occupied; no run launched")
        cmd = [v.replace("{run}", run) for v in c.command]
        if cmd[0] not in c.interpreters:
            raise Refusal("command interpreter is not on the allowlist")
        if shutil.disk_usage(run).free < c.min_free_bytes:
            raise Refusal("insufficient free disk for the run directory")
        env = {**c.environment, "PATH": os.path.dirname(cmd[0]) + ":/usr/bin:/bin",
               "PYTHONDONTWRITEBYTECODE": "1", "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1",
               "LC_ALL": "C.UTF-8", "CUDA_VISIBLE_DEVICES": c.gpu_uuid,
               "CUPY_CACHE_DIR": os.path.join(run, "cache/cupy"), "CUDA_CACHE_PATH": os.path.join(run, "cache/cuda"),
               "NUMBA_CACHE_DIR": os.path.join(run, "cache/numba"), "TMPDIR": os.path.join(run, "tmp"),
               "XDG_CACHE_HOME": os.path.join(run, "cache"), "MPLCONFIGDIR": os.path.join(run, "cache/matplotlib")}
        supervisor_source = read_bounded(SELF_PATH, MAX_SOURCE_BYTES)
        sources = {"controller": hashlib.sha256(supervisor_source).hexdigest()}
        for argument in cmd[1:]:
            if argument.endswith(".py") and os.path.isfile(argument):
                raw = read_bounded(argument, MAX_SOURCE_BYTES)
                real = os.path.realpath(argument)
                sources[real] = hashlib.sha256(raw).hexdigest()
                self.source_expect.setdefault(real, sources[real])
                with open(os.path.join(run, "used_" + os.path.basename(argument)), "wb") as stream:
                    stream.write(raw)
        with open(os.path.join(run, "controller_source.py"), "wb") as stream:
            stream.write(supervisor_source)
        cpu = (c.cpu_soft_s, c.cpu_hard_s)

        def limits():
            resource.setrlimit(resource.RLIMIT_CPU, cpu)
            resource.setrlimit(resource.RLIMIT_CORE, (CORE_LIMIT, CORE_LIMIT))
            resource.setrlimit(resource.RLIMIT_FSIZE, (FILE_LIMIT_BYTES, FILE_LIMIT_BYTES))
            resource.setrlimit(resource.RLIMIT_NOFILE, (NOFILE_LIMIT, NOFILE_LIMIT))

        if self.stop_signal is not None:
            raise Refusal("supervisor was signalled before launch; no run launched")
        self.launch_epoch = time.time()
        self.launch = dict(
            command=cmd, utc_start=iso_from_epoch(self.launch_epoch), physical_uuid=c.gpu_uuid,
            scope="per-event supervised serial run of the unchanged frozen model/input bootstrap",
            config_sha256=c.config_sha256, source_sha256=sources, supervisor_schema=SCHEMA_STATE,
            limits=dict(cpu_s=c.cpu_soft_s, cpu_hard_s=c.cpu_hard_s, wall_policy="per_event",
                        event_wall_s=c.event_wall_s, event_ids=list(c.event_ids),
                        wall_s=c.event_wall_s * len(c.event_ids), rss_bytes_polled=c.rss_limit_bytes,
                        rss_poll_interval_s=c.poll_s, device_driver_bytes=c.device_limit_mib << 20,
                        log_bytes=c.log_limit_bytes, file_bytes=FILE_LIMIT_BYTES, nofile=NOFILE_LIMIT, core=CORE_LIMIT,
                        on_limit="SIGSTOP the model process group and hold; never terminate"))
        self.clock = EventClock(c.event_ids, c.event_wall_s, self.launch_epoch)
        self.meta = RunMetadata(run, c.event_ids)
        with open(os.path.join(run, "stdout_LOCAL_ONLY.log"), "xb") as out, \
                open(os.path.join(run, "stderr_LOCAL_ONLY.log"), "xb") as err:
            self.child = subprocess.Popen(cmd, cwd=run, env=env, stdout=out, stderr=err, start_new_session=True,
                                          preexec_fn=limits)
        # From here on this supervisor owns the model: any failure pauses and holds, never kills.
        self.model_pid, self.phase = self.child.pid, "owner"
        st = read_proc_stat(self.model_pid)
        self.model_start = None if st is None else st.start_ticks
        self.launch.update(pid=self.model_pid, start_ticks=self.model_start)
        with open(os.path.join(run, "launch.json"), "x") as stream:
            stream.write(json.dumps(self.launch, indent=2) + "\n")

    # -- ticks --------------------------------------------------------------------------------------
    def _tick(self):
        self.seq += 1
        if self.cfg.mode == "spawn":
            code = self.child.poll()
            if code is not None:
                self._finalize_spawn(code)
            else:
                st = read_proc_stat(self.model_pid)
                if st is not None:
                    self._owner_guards(st)
        else:
            self._tick_attach()
        self._publish()

    def _model_status(self, st):
        """alive | zombie (certain: exited leader with no remaining thread) | gone."""
        if st is None or st.start_ticks != self.model_start:
            return "gone"
        if st.state == "Z":
            try:
                if os.listdir(f"/proc/{self.model_pid}/task") == [str(self.model_pid)]:
                    return "zombie"
            except OSError:
                pass
        return "alive"

    def _tick_attach(self):
        if self.phase == "shadow":
            self._shadow()
            if self.phase != "handoff_pending":
                return
        if self.phase == "handoff_pending":
            parent = read_proc_stat(self.parent_pid)
            if parent is None or parent.start_ticks != self.parent_start:
                self.phase = "owner"  # the stop was sent; parent loss is handled as an owner
            elif parent.state == "T":
                self.phase = "owner"
                self.handoff.update(parent_stop_confirmed_utc=utc_now(), parent_state="T",
                                    model_signalled_during_handoff=False)
                self._journal(dict(kind="handoff", **self.handoff))
        if self.phase in ("owner", "handoff_pending"):
            self._owner_attach()
        elif self.phase == "finishing":
            self._finishing_attach()

    def _arm_template(self):
        return dict(schema=SCHEMA_ARM, allow_handoff=True, run_dir=self.cfg.run_dir, gpu_uuid=self.cfg.gpu_uuid,
                    model_pid=self.model_pid, model_start_ticks=self.model_start,
                    old_parent_pid=self.parent_pid, old_parent_start_ticks=self.parent_start,
                    supervisor_pid=self.own_pid, supervisor_start_ticks=self.own_start)

    def _shadow(self):
        """Read-only. No signal can be sent from this method except the armed, revalidated parent stop."""
        c = self.cfg
        st = read_proc_stat(self.model_pid)
        if self.stop_signal is not None:
            return self._finalize("shadow_stopped_by_signal_original_supervisor_still_owner")
        if self._model_status(st) != "alive":
            return self._finalize("shadow_model_exited_under_original_supervisor")
        mismatches = self._attach_mismatches(st)
        if mismatches:
            raise Refusal("attach identity mismatch: " + "; ".join(mismatches))
        blockers, later = [], []
        for reason, detail in self._evaluate(st):
            # These two would be honoured by pausing right after handoff; they do not hide the model
            # from a takeover that preserves it. Everything else must be healthy first.
            (later if reason in (CPU_PENDING, "event_wall_limit") else blockers).append(f"{reason}: {detail}")
        if not self.clock.resolved:
            blockers.append("event clock unresolved: " + ("; ".join(self.meta_errors) or "boundary frame not located"))
        try:
            observed = dict(fsize=_rlimit(resource.prlimit(self.model_pid, resource.RLIMIT_FSIZE)),
                            nofile=_rlimit(resource.prlimit(self.model_pid, resource.RLIMIT_NOFILE)),
                            core=_rlimit(resource.prlimit(self.model_pid, resource.RLIMIT_CORE)))
            self.resources["observed_rlimits"] = observed
            if observed != dict(fsize=[FILE_LIMIT_BYTES] * 2, nofile=[NOFILE_LIMIT] * 2, core=[CORE_LIMIT] * 2):
                blockers.append("model file/fd/core limits differ from the retained gates")
        except OSError as exc:
            blockers.append("model limits unreadable: " + str(exc)[:100])
        parent = read_proc_stat(self.parent_pid)
        if parent is None or parent.state in ("T", "t"):
            blockers.append("old parent is already stopped or traced")
        if os.path.lexists(os.path.join(c.run_dir, "exit.json")):
            blockers.append("the original exit receipt already exists")
        self.blockers, self.post_handoff_pauses, self.ready = blockers[:16], later, not blockers
        arm_sha, self.arm_problems = None, []
        try:
            raw = read_bounded(c.arm_path, 65536)
            arm_sha = hashlib.sha256(raw).hexdigest()
            self.arm_problems = validate_arm(json.loads(raw), self._arm_template())
        except FileNotFoundError:
            self.arm_problems = ["arm file absent"]
        except (OSError, ValueError) as exc:
            self.arm_problems = ["arm file unreadable or incomplete: " + str(exc)[:100]]
        if not self.ready or self.arm_problems:
            return None
        # Armed. Revalidate every identity immediately before the single parent stop.
        st = read_proc_stat(self.model_pid)
        mismatches = self._attach_mismatches(st)
        parent = read_proc_stat(self.parent_pid)
        if mismatches or self._model_status(st) != "alive" or parent is None or parent.state in ("T", "t", "Z"):
            raise Refusal("revalidation before handoff failed: " + "; ".join(mismatches or ["process state changed"]))
        self._signal("old_parent", signal.SIGSTOP, "armed_handoff_stop_original_parent_only")
        self.phase = "handoff_pending"
        self.handoff = dict(requested_utc=utc_now(), arm_sha256=arm_sha, old_parent_pid=self.parent_pid,
                            old_parent_start_ticks=self.parent_start, model_pid=self.model_pid,
                            model_start_ticks=self.model_start, parent_stop_confirmed_utc=None,
                            accepted_prefix_at_handoff=list(self.clock.event_ids[:self.clock.accepted]),
                            event_elapsed_active_s_at_handoff=round(self.clock.elapsed(time.monotonic()), 3))
        self._await_state(self.parent_pid, self.parent_start, "T", 5.0)
        return None

    def _owner_attach(self):
        st = read_proc_stat(self.model_pid)
        if self._model_status(st) != "alive":
            self.exit_seen += 1
            if self.exit_seen >= 2:  # certain on two consecutive observations
                self.clock.freeze(time.monotonic())
                self.phase = "finishing"
                self.fin = dict(started_mono=time.monotonic(), exit_observed_utc=utc_now(), parent_signalled=False,
                                parent_unavailable=False, parent_resumed_utc=None, model_state_at_parent_resume=None)
            return
        self.exit_seen = 0
        if self.phase == "handoff_pending":
            return
        mismatches = model_identity_mismatches(st, pid=self.model_pid, start_ticks=self.model_start)
        if mismatches:
            self._hold_error("model_ownership_unauthenticated", "; ".join(mismatches))
            return
        parent = read_proc_stat(self.parent_pid)
        if (parent is None or parent.start_ticks != self.parent_start or parent.state == "Z"
                or st.ppid != self.parent_pid):
            if not self.parent_lost:
                self._error("old_parent_lost", "original parent disappeared; original reaping is impossible")
            self.parent_lost = True
            self._pause_model("old_parent_lost", "model preserved; no reaping or success can be claimed",
                              require_parent=False)
        elif parent.state != "T":
            # Resuming the obsolete parent early would let its expired whole-run limit act.
            self._error("old_parent_found_running_restopped", parent.state)
            self._signal("old_parent", signal.SIGSTOP, "reassert_original_parent_stop")
        self._owner_guards(st)

    def _read_old_exit(self):
        try:
            raw = read_bounded(os.path.join(self.cfg.run_dir, "exit.json"), MAX_SMALL_JSON_BYTES)
            rec = json.loads(raw)
        except (OSError, ValueError):
            return None, None
        if (type(rec) is not dict or rec.get("pid") != self.model_pid or str(rec.get("start_ticks")) != self.model_start
                or rec.get("reaped") is not True or type(rec.get("exit_code")) is not int):
            return None, None
        return rec, hashlib.sha256(raw).hexdigest()

    def _finishing_attach(self):
        f = self.fin
        st = read_proc_stat(self.model_pid)
        status = self._model_status(st)
        if status == "alive":
            self._hold_error("model_alive_during_finishing", "the original parent is not resumed")
            return
        if not f["parent_signalled"] and not f["parent_unavailable"]:
            parent = read_proc_stat(self.parent_pid)
            if self.parent_lost or parent is None or parent.start_ticks != self.parent_start or parent.state == "Z":
                f["parent_unavailable"] = True
                self._hold_error("old_parent_unavailable_for_reaping", "no original reaping can be claimed")
            else:
                # The model is certainly exited. A parent stopped mid-loop can
                # still record an obsolete wall_limit before its genuine wait;
                # retain that historical field and judge our effective policy.
                self._signal("old_parent", signal.SIGCONT, "model_exited_resume_original_parent_to_reap")
                f.update(parent_signalled=True, parent_resumed_utc=utc_now(), model_state_at_parent_resume=status)
            return
        rec, sha = self._read_old_exit()
        waited = time.monotonic() - f["started_mono"]
        verified = rec is not None and status == "gone" and f["parent_signalled"]
        if not verified and waited <= self.cfg.exit_wait_s:
            return
        self.reaping = dict(
            method="original_parent_wait", verified=verified, old_parent_resumed_utc=f["parent_resumed_utc"],
            old_parent_resumed_only_after_model_exit=f["parent_signalled"],
            model_state_at_parent_resume=f["model_state_at_parent_resume"], model_exit_observed_utc=f["exit_observed_utc"],
            model_process_absent_after=status == "gone", original_exit_receipt_present=rec is not None,
            original_exit_receipt_sha256=sha,
            original_exit_code=None if rec is None else rec["exit_code"],
            original_reaped=None if rec is None else rec["reaped"],
            original_termination_reason=None if rec is None else rec.get("termination_reason"),
            original_termination_reason_note=("historical field of the obsolete whole-run controller; it may name its "
                                              "expired limit although the model had already exited by itself"),
            waited_s=round(waited, 2))
        self._finalize("model_exited" if verified else "model_exited_reaping_unverified",
                       exit_code=None if rec is None else rec["exit_code"])

    def _finalize_spawn(self, code):
        self.clock.freeze(time.monotonic())
        reason = self.violations[0]["reason"] if self.violations else None
        if reason is None and self.hold_error:
            reason = "supervisor_error_hold"
        if reason is None and code < 0:
            reason = "child_" + signal.Signals(-code).name
        legacy = dict(self.launch, exit_code=code, reaped=True, termination_reason=reason,
                      elapsed_s=time.monotonic() - self.started_mono, peak_rss_bytes=self.resources["peak_rss_bytes"],
                      peak_driver_device_bytes=self.resources["peak_driver_device_bytes"], utc_end=utc_now())
        try:
            with open(os.path.join(self.cfg.run_dir, "exit.json"), "x") as stream:
                stream.write(json.dumps(legacy, indent=2) + "\n")
        except OSError as exc:
            self._hold_error("run_exit_receipt_write_failed", exc)
        self.reaping = dict(method="supervisor_popen_wait", verified=True, exit_code=code,
                            model_process_absent_after=self._model_status(read_proc_stat(self.model_pid)) == "gone")
        self._finalize("model_exited", exit_code=code)

    # -- records ------------------------------------------------------------------------------------
    def _native_result(self):
        out = dict(present=False, complete=False, physical_complete=False, movie_history_complete=False)
        try:
            doc = json.loads(read_bounded(os.path.join(self.cfg.run_dir, "model", "result.json"), MAX_RESULT_BYTES))
        except (OSError, ValueError) as exc:
            out["error"] = str(exc)[:200]
            return out
        if type(doc) is dict:
            out.update(present=True, **{k: doc.get(k) is True for k in ("complete", "physical_complete",
                                                                         "movie_history_complete")})
        return out

    def _view(self):
        c = self.cfg
        now_wall, now_mono = time.time(), time.monotonic()
        st = None if self.model_pid is None else read_proc_stat(self.model_pid)
        if st is not None and self.model_start is not None and st.start_ticks != self.model_start:
            st = None
        parent = None if self.parent_pid is None else read_proc_stat(self.parent_pid)
        if parent is not None and parent.start_ticks != self.parent_start:
            parent = None
        return dict(
            schema=SCHEMA_STATE, utc=utc_now(), sequence=self.seq, mode=c.mode, phase=self.phase, status=self.status,
            outcome=self.outcome, complete=False, physical_completion_claimed=False,
            supervisor=dict(pid=self.own_pid, start_ticks=self.own_start, source=SELF_PATH,
                            source_sha256=c.expected_sha256.get(SELF_PATH), config_sha256=c.config_sha256),
            model=dict(pid=self.model_pid, start_ticks=self.model_start, state=None if st is None else st.state,
                       ppid=None if st is None else st.ppid, pgid=None if st is None else st.pgrp,
                       sid=None if st is None else st.session, expected_entry=c.entry),
            old_parent=None if c.mode != "attach" else dict(
                pid=self.parent_pid, start_ticks=self.parent_start, state=None if parent is None else parent.state,
                lost=self.parent_lost),
            run_dir=c.run_dir, gpu_uuid=c.gpu_uuid,
            policy=dict(c.policy, event_ids=list(c.event_ids), cpu_margin_s=c.cpu_margin_s, file_limit_bytes=FILE_LIMIT_BYTES,
                        nofile_limit=NOFILE_LIMIT, core_limit=CORE_LIMIT, poll_s=c.poll_s,
                        gpu_query_timeout_s=GPU_QUERY_TIMEOUT_S, fixture=c.fixture is not None,
                        on_guard="SIGSTOP authenticated model process group and hold; never SIGTERM/SIGKILL",
                        automatic_resume="only a pause made by this supervisor's CPU-limit protection"),
            shadow=None if c.mode != "attach" else dict(
                ready=self.ready, blockers=self.blockers, arm_problems=self.arm_problems[:8],
                post_handoff_immediate_pause_reasons=self.post_handoff_pauses[:4],
                arm_path=c.arm_path, arm_template=self._arm_template()),
            handoff=self.handoff,
            event_clock=None if self.clock is None or self.clock.anchor is None else self.clock.snapshot(now_wall, now_mono),
            metadata=dict(errors=self.meta_errors, index=None if self.meta is None else self.meta.index_facts,
                          native_progress=None if self.meta is None else self.meta.native),
            resources=self.resources, cpu_limit_history=self.cpu_limit_history,
            pause=self.pause, pause_history=self.pause_history, violations=self.violations,
            hold_error=self.hold_error, errors=self.errors, error_counts=self.error_counts,
            signals=self.signal_journal, signal_count=self.signal_count,
            stop_signal=None if self.stop_signal is None else signal.Signals(self.stop_signal).name,
            old_source_receipt=None if self.launch is None else dict(
                launch_sha256=self.launch_sha256, source_sha256=self.launch.get("source_sha256"),
                original_utc_start=self.launch.get("utc_start")))

    def _publish(self):
        if self.phase == "shadow":
            self.status = "shadow_ready_awaiting_arm" if self.ready else "shadow_not_ready"
        elif self.phase == "handoff_pending":
            self.status = "handoff_parent_stop_pending"
        elif self.phase == "owner":
            if self.pause is not None:
                self.status = "paused:" + self.pause["reason"]
            elif self.hold_error:
                self.status = "error_hold_model_not_signalled"
            else:
                self.status = "supervising"
        elif self.phase == "finishing":
            self.status = "model_exited_awaiting_original_reaping"
        if self.state_created and self.phase != "done":
            write_atomic(self.cfg.state_path, self._view())
        self._announce()

    def _refuse(self, reason):
        """No ownership was taken and nothing is signalled."""
        self.phase, self.status, self.outcome, self.exit_code = "done", "refused", "refused", 3
        self._error("refused", reason)
        if self.state_created:
            try:
                write_atomic(self.cfg.state_path, dict(self._view(), refusal=str(reason)[:1000]), sync=True)
            except Exception:  # noqa: BLE001
                pass
        try:
            print(json.dumps(dict(status="refused", reason=str(reason)[:1000], signals_sent=self.signal_count)),
                  flush=True)
        except Exception:  # noqa: BLE001
            pass
        return self.exit_code

    def _finalize(self, outcome, *, exit_code=None):
        # Poll final metadata even if the last scheduled boundary and natural
        # exit happened between observations. Validate sources before success.
        final_triggers = []
        if self.clock is not None and self.meta is not None:
            try:
                self._g_clock(final_triggers)
            except Exception as exc:
                final_triggers.append(("monitor_exception", f"final_clock:{type(exc).__name__}:{exc}"[:240]))
        if not outcome.startswith("shadow") and (self.clock is None or not self.clock.resolved
                or self.clock.accepted != len(self.cfg.event_ids)):
            final_triggers.append(("final_event_clock_unresolved", "all accepted event boundaries must resolve before completion"))
        try:
            self._g_source(final_triggers, force=True)
        except Exception as exc:
            final_triggers.append(("source_changed", str(exc)[:100]))
        for reason, detail in final_triggers:
            self._violation(reason, detail)
        source_changed = [t for t in final_triggers if t[0] == "source_changed"]
        native = self._native_result()
        never_owned = outcome.startswith("shadow")
        success = (outcome == "model_exited" and exit_code == 0 and native["complete"] and native["physical_complete"]
                   and native["movie_history_complete"] and not self.violations and not self.hold_error
                   and self.pause is None and self.reaping is not None and self.reaping.get("verified") is True)
        if self.clock is not None:
            self.clock.freeze(time.monotonic())
        self.outcome = outcome
        self.status = "complete" if success else outcome + "_incomplete"
        view = self._view()
        receipt = dict(view, schema=SCHEMA_EXIT, success=success, complete=success, physical_completion_claimed=success,
                       model_exit_code=exit_code, native_result=native, reaping=self.reaping,
                       ownership_assumed=not never_owned,
                       held_at_exit=self.pause is not None,
                       sources_unchanged_at_exit=not source_changed,
                       original_receipts="launch.json and any original exit.json are historical and were not written here",
                       total_supervision_s=round(time.monotonic() - self.started_mono, 2))
        if view.get("old_source_receipt") is not None:
            receipt["old_source_receipt"] = dict(view["old_source_receipt"], unchanged=not source_changed)
        try:
            write_exclusive(self.cfg.exit_path, receipt)
        except Exception as exc:  # noqa: BLE001
            self._error("exit_receipt_write_failed", exc)
            success = False
        self.phase = "done"
        self.exit_code = 0 if success else (3 if never_owned else 2)
        if self.state_created:
            try:
                write_atomic(self.cfg.state_path, dict(receipt, schema=SCHEMA_STATE, phase="done", success=success,
                                                       complete=success), sync=True)
            except Exception as exc:  # noqa: BLE001
                self._error("final_state_write_failed", exc)
        self._announce()
        return None


def main(argv=None):
    parser = argparse.ArgumentParser(allow_abbrev=False, description=__doc__.split("\n\n")[0])
    parser.add_argument("--mode", required=True, choices=("attach", "spawn"))
    parser.add_argument("--config", required=True)
    args = parser.parse_args(argv)
    try:
        config = load_config(args.config, args.mode)
        # Production: no fixture object and no probe argument exist on this path.
        supervisor = Supervisor(config, install_signal_handlers=True)
    except Refusal as exc:
        print(json.dumps(dict(status="refused", reason=str(exc)[:1000], signals_sent=0)), flush=True)
        return 3
    return supervisor.run()


if __name__ == "__main__":
    raise SystemExit(main())
