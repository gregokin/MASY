"""Local, opt-in observations of native water calls; no physics or restart codec.

The temporary instance adapter delegates each step exactly once to the original
bound method. It records exceptions before the native evolve loop can catch them,
including attempts beyond that loop's retained-message limit. It never reads a
device array during stepping. Diagnostic payloads must remain on the local host.
"""
from __future__ import annotations

import contextlib
from collections.abc import Mapping
import dataclasses
import json
import os
from pathlib import Path
import traceback


MAX_LOG_BYTES = 4 << 30
PART_BYTES = 128 << 20
MAX_RECORD_BYTES = 4 << 20


def metadata(value):
    """Describe native structure without transferring or printing array values."""
    if value is None or type(value) in (str, int, bool):
        return value
    if type(value) is float:
        return {"float_hex": value.hex()}  # also preserves native inf/nan diagnostics
    if (not hasattr(value, "__cuda_array_interface__") and getattr(value, "shape", None) == ()
            and hasattr(value, "item")):
        return metadata(value.item())
    if hasattr(value, "shape") and hasattr(value, "dtype"):
        return {"array_shape": list(value.shape), "dtype": str(value.dtype),
                "backend": "cuda" if hasattr(value, "__cuda_array_interface__") else "host"}
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return {"type": type(value).__name__, "fields": {
            f.name: metadata(getattr(value, f.name)) for f in dataclasses.fields(value)}}
    if isinstance(value, Mapping):
        return {str(k): metadata(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [metadata(v) for v in value]
    if hasattr(value, "item") and not hasattr(value, "__cuda_array_interface__"):
        return metadata(value.item())
    return {"unserialized_type": type(value).__module__ + "." + type(value).__qualname__}


class WaterDiagnostics:
    """One append-only, bounded local journal, opened exclusively for a new run."""

    def __init__(self, path, *, max_bytes=MAX_LOG_BYTES, part_bytes=PART_BYTES):
        self.path = Path(path)
        self.stream = self.path.open("xb", buffering=0)
        self.max_bytes, self.bytes, self.part_bytes, self.part_size = max_bytes, 0, part_bytes, 0
        self.parts = [self.path]
        self.failed = None
        self.last_state = self.last_record = None
        self.attempts = self.rejected = self.accepted = 0

    def write(self, kind, **values):
        if self.failed is not None:
            raise self.failed
        try:
            raw = (json.dumps({"kind": kind, **values}, sort_keys=True, allow_nan=False) + "\n").encode()
            if (len(raw) > min(MAX_RECORD_BYTES, self.part_bytes)
                    or self.bytes + len(raw) > self.max_bytes):
                raise OSError("water diagnostic journal reached its explicit byte budget")
            if self.part_size + len(raw) > self.part_bytes:
                self.sync()
                self.stream.close()
                path = self.path.with_name(self.path.stem + f".part{len(self.parts):04d}" + self.path.suffix)
                self.stream = path.open("xb", buffering=0)
                self.parts.append(path)
                self.part_size = 0
            done = 0
            while done < len(raw):
                n = self.stream.write(raw[done:])
                if not n:
                    raise OSError("short water diagnostic write")
                done += n
            self.bytes += done
            self.part_size += done
        except Exception as exc:
            self.failed = exc
            raise

    def sync(self):
        if self.failed is not None:
            raise self.failed
        try:
            os.fsync(self.stream.fileno())
        except Exception as exc:
            self.failed = exc
            raise

    def close(self):
        self.stream.close()

    @contextlib.contextmanager
    def observe_steps(self, event, *, event_id, occurrence_kind):
        """Observe the original bound step; restore its exact prior instance slot.

        Native exceptions are re-raised unchanged even if logging also fails. A
        logging failure after a native success stops before the next step and the
        successfully returned state remains available for inspection.
        """
        original = event.step
        had_slot = "step" in event.__dict__
        slot = event.__dict__.get("step")

        def observed(state, rain_rate_m_per_s, dt_s, **kwargs):
            if self.failed is not None:
                raise self.failed
            self.last_state = state
            self.attempts += 1
            try:
                result = original(state, rain_rate_m_per_s, dt_s, **kwargs)
            except BaseException as exc:
                self.rejected += 1
                try:
                    self.write("native_step_exception", event_id=event_id, occurrence_kind=occurrence_kind,
                        attempt=self.attempts, t_s_hex=float(state.t_s).hex(), dt_tried_s_hex=float(dt_s).hex(),
                        rain_rate_m_per_s_hex=float(rain_rate_m_per_s).hex(), kwargs=metadata(kwargs),
                        exception_type=type(exc).__module__ + "." + type(exc).__qualname__,
                        message=str(exc), traceback="".join(traceback.format_exception(exc)))
                    self.sync()
                except Exception as logging_error:
                    self.failed = logging_error  # also latch argument/traceback construction failures
                raise
            self.last_state, self.last_record = result.state, result.record
            self.accepted += 1
            return result

        event.step = observed
        try:
            yield
        finally:
            if had_slot:
                event.step = slot
            else:
                del event.step

    def evolve_result(self, result, *, event_id, occurrence_kind, call, start_s):
        self.last_state = result.state
        if result.last_record is not None:
            self.last_record = result.last_record
        fields = {f.name: getattr(result, f.name) for f in dataclasses.fields(result)
                  if f.name not in ("state", "last_record")}
        # No device data: the native result's rejection messages and scalar
        # counters are represented exactly, including hexadecimal float values.
        self.write("native_evolve_result", event_id=event_id, occurrence_kind=occurrence_kind,
            call=call, start_s_hex=float(start_s).hex(), end_s_hex=float(result.state.t_s).hex(),
            result=metadata(fields), native_rejection_messages_omitted=max(
                0, int(result.n_rejected_attempts) - len(result.rejections)),
            observed_step_attempts=self.attempts, observed_step_exceptions=self.rejected,
            observer_counter_scope="run_cumulative",
            last_accepted_record=metadata(result.last_record))
        self.sync()

