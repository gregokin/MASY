"""Bounded source-only Claude review, with an owned and reaped child."""
from pathlib import Path
import datetime
import hashlib
import json
import subprocess
import time
import uuid

root = Path(__file__).resolve().parent.parent
packet = root / "review_source"
receipt_path = root / "review_launch.json"
if receipt_path.exists():
    raise RuntimeError("review launch already recorded")
prompt = (packet / "prompt.md").read_text()
help_text = (root / "claude_help_stdout.txt").read_text()
session = str(uuid.uuid4())
command = ["claude", "--print", "--permission-mode", "dontAsk",
    "--output-format", "json", "--session-id", session,
    "--tools", "Read,Glob,Grep", "--allowedTools", "Read,Glob,Grep",
    "--strict-mcp-config", "--mcp-config", str(packet / "empty_mcp.json"),
    "--max-budget-usd", "10", "--effort", "medium"]
if "--restricted" in help_text:
    command.append("--restricted")
if "--permission-prompts" in help_text:
    command += ["--permission-prompts", "none"]
command += ["--append-system-prompt",
    "Independent source-only review. Read only the supplied packet directory. "
    "No shell, execution, edits, agents, network tools or outside files. "
    "Actual datasets, simulation arrays and raw model logs are not authorized.",
    "--", prompt]
record = dict(command=command, cwd=str(packet), session_id=session,
    prompt_sha256=hashlib.sha256(prompt.encode()).hexdigest(),
    submitted_files=[dict(path=str(p.relative_to(packet)), bytes=p.stat().st_size,
        sha256=hashlib.sha256(p.read_bytes()).hexdigest())
        for p in sorted(packet.rglob("*")) if p.is_file()],
    source_only=True, allowed_tools=["Read", "Glob", "Grep"], wall_limit_s=600,
    utc_start=datetime.datetime.now(datetime.timezone.utc).isoformat())
started = time.monotonic()
with (root / "review_stdout.json").open("xb") as out, (root / "review_stderr.log").open("xb") as err:
    child = subprocess.Popen(command, cwd=packet, stdin=subprocess.DEVNULL,
        stdout=out, stderr=err)
    record.update(pid=child.pid,
        start_ticks=Path(f"/proc/{child.pid}/stat").read_text().rsplit(")", 1)[1].split()[19],
        reaped=False)
    receipt_path.write_text(json.dumps(record, indent=2) + "\n")
    print(json.dumps(dict(pid=child.pid, session_id=session)), flush=True)
    timed_out = False
    try:
        code = child.wait(timeout=600)
    except subprocess.TimeoutExpired:
        timed_out = True
        child.terminate()
        try:
            code = child.wait(timeout=10)
        except subprocess.TimeoutExpired:
            child.kill()
            code = child.wait()
record.update(exit_code=code, reaped=True, timed_out=timed_out,
    wall_s=time.monotonic() - started,
    utc_end=datetime.datetime.now(datetime.timezone.utc).isoformat(),
    stdout_sha256=hashlib.sha256((root / "review_stdout.json").read_bytes()).hexdigest(),
    stderr_sha256=hashlib.sha256((root / "review_stderr.log").read_bytes()).hexdigest())
receipt_path.write_text(json.dumps(record, indent=2) + "\n")
print(json.dumps(dict(exit_code=code, reaped=True, wall_s=record["wall_s"])), flush=True)
