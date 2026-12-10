"""Three-event (wind_1, water_1, wind_2) entry to the UNCHANGED per-event supervisor.

    python -B supervisor_wtw.py --vendor <supervisor.py> --vendor-sha256 <SHA256>
        --mode attach|spawn --config <JSON>      (one command line)

The pinned vendor supervisor is production four-event only. This adapter holds no
supervision, resource, signal or completion logic of its own. It

  1. reads the vendor source once, refuses unless its bytes match the external
     SHA-256, and executes exactly those bytes as a module;
  2. refuses unless that module is the reviewed four-event supervisor (its event
     tuple, configuration schema and production policy are the known values);
  3. refuses unless the configuration declares exactly the three event IDs, the
     unchanged production policy (144000 s wall PER EVENT included), and pins this
     adapter, the vendor and every file named on the model command line in
     ``expected_sha256`` - so the vendor's own continuous source guard covers them;
  4. sets ONE vendor module attribute, ``EVENT_IDS``, to the three IDs;
  5. calls the vendor's genuine ``main``.

It never touches the vendor file, another supervisor, another run or any process.
It sends no signal and spawns nothing; the vendor does both exactly as before.
Standard library only. No test, qualification or scientific claim is made here.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import stat
import types

SCHEMA_RECEIPT = "masy.per_event_supervision.wtw_adapter.v1"
EVENT_IDS = ("wind_1", "water_1", "wind_2")
# What the reviewed vendor must be before the one attribute is set.
VENDOR_EVENT_IDS = ("wind_1", "water_1", "wind_2", "water_2")
VENDOR_SCHEMA_CONFIG = "masy.per_event_supervision.config.v1"
VENDOR_POLICY = dict(event_wall_s=144000, aggregate_cpu_soft_s=576000, aggregate_cpu_hard_s=576010,
                     rss_limit_bytes=6 << 30, driver_device_limit_mib=11136, per_log_limit_bytes=4 << 20)
VENDOR_INTERFACE = ("main", "load_config", "build_config", "read_bounded", "write_exclusive", "_path", "_private_dir")
VENDOR_MODULE = "masy_wtw_vendor_supervisor"
MAX_VENDOR_BYTES = 4 << 20
MAX_STATE_BYTES = 8 << 20
RECEIPT_SUFFIX = ".wtw_adapter.json"

SELF_PATH = os.path.realpath(__file__)
_HEX = re.compile(r"[0-9a-f]{64}\Z")


class AdapterRefusal(Exception):
    """Nothing was launched, signalled or owned."""


def _read_pinned(path, cap):
    """One regular non-symlink file under a byte cap, read once."""
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC)
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode) or st.st_size > cap:
            raise AdapterRefusal("vendor supervisor is not a regular file within its byte cap")
        parts, n = [], 0
        while True:
            data = os.read(fd, min(1 << 20, cap + 1 - n))
            if not data:
                break
            n += len(data)
            if n > cap:
                raise AdapterRefusal("vendor supervisor grew beyond its byte cap")
            parts.append(data)
        return b"".join(parts)
    finally:
        os.close(fd)


def load_vendor(path, expected_sha256):
    """Execute exactly the hashed vendor bytes as a module. Returns ``(module, sha256)``.

    The module is not ``__main__`` and is not registered in ``sys.modules``; its
    ``__file__`` is the canonical vendor path, so the vendor's own ``SELF_PATH``
    and source guard name the real pinned file.
    """
    if type(expected_sha256) is not str or _HEX.fullmatch(expected_sha256) is None:
        raise AdapterRefusal("--vendor-sha256 must be a lowercase SHA-256")
    if (type(path) is not str or "\0" in path or not os.path.isabs(path) or os.path.normpath(path) != path
            or os.path.realpath(path) != path):
        raise AdapterRefusal("--vendor must be the canonical absolute path of the pinned supervisor")
    if path == SELF_PATH:
        raise AdapterRefusal("the vendor supervisor cannot be this adapter")
    try:
        raw = _read_pinned(path, MAX_VENDOR_BYTES)
    except OSError as exc:
        raise AdapterRefusal("vendor supervisor unreadable: " + str(exc)[:200]) from None
    actual = hashlib.sha256(raw).hexdigest()
    if actual != expected_sha256:
        raise AdapterRefusal("vendor supervisor differs from its external SHA-256")
    module = types.ModuleType(VENDOR_MODULE)
    module.__file__ = path
    exec(compile(raw, path, "exec"), module.__dict__)  # the hashed bytes, not a second read of the file
    if (getattr(module, "EVENT_IDS", None) != VENDOR_EVENT_IDS or getattr(module, "SCHEMA_CONFIG", None) != VENDOR_SCHEMA_CONFIG
            or getattr(module, "PRODUCTION_POLICY", None) != VENDOR_POLICY or getattr(module, "SELF_PATH", None) != path
            or not all(callable(getattr(module, name, None)) for name in VENDOR_INTERFACE)):
        raise AdapterRefusal("the pinned file is not the reviewed four-event per-event supervisor")
    return module, actual


def bind_three_events(vendor):
    """The single change made to the vendor module."""
    if vendor.EVENT_IDS != VENDOR_EVENT_IDS:
        raise AdapterRefusal("the vendor event tuple was already changed")
    vendor.EVENT_IDS = EVENT_IDS
    return vendor


def check_config(vendor, config_path, vendor_sha256):
    """Three-event and pinning requirements the vendor cannot express. Returns ``(document, config_sha256)``.

    Every other field stays the vendor's own strict validation in its ``build_config``.
    """
    try:
        raw = vendor.read_bounded(config_path, vendor.MAX_SMALL_JSON_BYTES)
        doc = json.loads(raw)
        own_sha256 = hashlib.sha256(vendor.read_bounded(SELF_PATH, vendor.MAX_SOURCE_BYTES)).hexdigest()
    except (OSError, ValueError) as exc:
        raise AdapterRefusal("configuration or adapter source unreadable: " + str(exc)[:200]) from None
    if type(doc) is not dict:
        raise AdapterRefusal("configuration must be a JSON object")
    if doc.get("event_ids") != list(EVENT_IDS):
        raise AdapterRefusal("event_ids must be exactly wind_1, water_1, wind_2 in order; no fourth event exists here")
    for key, value in VENDOR_POLICY.items():
        if type(doc.get(key)) is not int or doc[key] != value:
            raise AdapterRefusal(f"{key} must be the unchanged production integer {value}")
    expected = doc.get("expected_sha256")
    if type(expected) is not dict:
        raise AdapterRefusal("expected_sha256 must be a path -> SHA-256 object")
    if expected.get(SELF_PATH) != own_sha256:
        raise AdapterRefusal("expected_sha256 must pin this adapter source at its current SHA-256: " + SELF_PATH)
    if expected.get(vendor.SELF_PATH) != vendor_sha256:
        raise AdapterRefusal("expected_sha256 must pin the vendor supervisor at the external SHA-256")
    command = doc.get("command", [])
    if type(command) is list:
        for argument in command[1:]:
            if type(argument) is not str or "\0" in argument or not os.path.isabs(argument):
                continue
            pinned = None
            if os.path.isfile(argument):
                pinned = os.path.realpath(argument)
            elif os.path.isfile(os.path.join(argument, "input_manifest.json")):
                pinned = os.path.realpath(os.path.join(argument, "input_manifest.json"))
            if pinned is not None and pinned not in expected:
                raise AdapterRefusal("a file named by the model command is not pinned in expected_sha256: " + pinned)
    return doc, hashlib.sha256(raw).hexdigest()


def _refuse(reason):
    print(json.dumps(dict(status="refused", adapter=SCHEMA_RECEIPT, reason=str(reason)[:1000], signals_sent=0)), flush=True)
    return 3


def main(argv=None):
    parser = argparse.ArgumentParser(allow_abbrev=False, description=__doc__.split("\n\n")[0])
    parser.add_argument("--vendor", required=True)
    parser.add_argument("--vendor-sha256", required=True)
    parser.add_argument("--mode", required=True, choices=("attach", "spawn"))
    parser.add_argument("--config", required=True)
    args = parser.parse_args(argv)
    try:
        vendor, vendor_sha256 = load_vendor(args.vendor, args.vendor_sha256)
        doc, config_sha256 = check_config(vendor, args.config, vendor_sha256)
        try:
            state_path = vendor._path(doc.get("state_path"), "state_path")
            vendor._private_dir(os.path.dirname(state_path), "state_path")
            vendor._private_dir(os.path.dirname(SELF_PATH), "adapter source")
        except vendor.Refusal as exc:
            raise AdapterRefusal(str(exc)) from None
        if os.path.lexists(state_path):
            raise AdapterRefusal("state_path already exists; another supervisor may own this run")
        bind_three_events(vendor)
        receipt_path = state_path + RECEIPT_SUFFIX
        receipt = dict(schema=SCHEMA_RECEIPT, adapter=dict(source=SELF_PATH, sha256=doc["expected_sha256"][SELF_PATH]),
                       vendor=dict(source=vendor.SELF_PATH, sha256=vendor_sha256, original_event_ids=list(VENDOR_EVENT_IDS)),
                       event_ids=list(EVENT_IDS), event_wall_s=VENDOR_POLICY["event_wall_s"], policy=dict(VENDOR_POLICY),
                       mode=args.mode, config=os.path.realpath(args.config), config_sha256=config_sha256,
                       vendor_attributes_set=["EVENT_IDS"], pid=os.getpid(), complete=False,
                       physical_completion_claimed=False)
        try:
            vendor.write_exclusive(receipt_path, receipt)
        except OSError as exc:
            raise AdapterRefusal("adapter receipt could not be written exclusively: " + str(exc)[:200]) from None
    except AdapterRefusal as exc:
        return _refuse(exc)
    print(json.dumps(dict(status="adapter_bound", **{k: receipt[k] for k in ("schema", "adapter", "vendor", "event_ids",
                                                                           "config_sha256")})), flush=True)
    code = vendor.main(["--mode", args.mode, "--config", args.config])
    if not os.path.lexists(state_path):
        # The vendor refused before creating any state: this receipt describes nothing.
        try:
            os.unlink(receipt_path)
        except OSError:
            pass
        return code
    if code == 0:
        # A success must be of the configuration checked above, with all three events and no other.
        try:
            state = json.loads(vendor.read_bounded(state_path, MAX_STATE_BYTES))
            agrees = (state["supervisor"]["config_sha256"] == config_sha256
                      and state["policy"]["event_ids"] == list(EVENT_IDS)
                      and state["event_clock"]["accepted_prefix"] == list(EVENT_IDS))
        except (OSError, ValueError, KeyError, TypeError):
            agrees = False
        if not agrees:
            print(json.dumps(dict(status="adapter_incomplete", reason="the supervised configuration or accepted events "
                                  "differ from the three-event configuration this adapter checked")), flush=True)
            return 2
    return code


if __name__ == "__main__":
    raise SystemExit(main())
