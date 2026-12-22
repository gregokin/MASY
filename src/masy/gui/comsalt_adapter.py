"""MSL-owned COMSALT I/O glue. External program code is never distributed here.

The adapter selects inputs to the supplied MATLAB functions. Threshold search,
trajectories, splash, steady-state iteration and flux remain COMSALT's code;
the final Form B fit belongs to MAPLE. No numerical solver is copied here.
"""
from __future__ import annotations

import base64
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import time
import signal
import stat


ADAPTER = "msl-comsalt-matlab-v1"
REPORT_SCHEMA = "msl-comsalt-matlab-calibration-v1"
POWERSHELL = Path("/mnt/c/Windows/System32/WindowsPowerShell/v1.0/powershell.exe")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def tree_bytes(root, *, exclude=()):
    """Sample ordinary files, tolerating atomic temp-file publication/removal."""
    total = 0
    excluded = tuple(Path(p) for p in exclude)
    def on_error(exc):
        if not isinstance(exc, (FileNotFoundError, NotADirectoryError)): raise exc
    for directory, dirs, names in os.walk(root, onerror=on_error):
        current = Path(directory)
        dirs[:] = [name for name in dirs if not any((current / name).is_relative_to(p) for p in excluded)]
        for name in names:
            path = current / name
            try:
                info = path.stat(follow_symlinks=False)
                if stat.S_ISREG(info.st_mode): total += info.st_size
            except (FileNotFoundError, NotADirectoryError):
                continue
    return total


def normal_path(value):
    """Accept a worker path, Windows drive path or this WSL worker's UNC path."""
    if not isinstance(value, str) or not value.strip() or "\0" in value or "\n" in value:
        raise ValueError("Choose an ordinary absolute path on the calibration worker.")
    text = value.strip()
    if os.name != "nt":
        text = text.replace("\\", "/")
        if text.lower().startswith(("//wsl.localhost/", "//wsl$/")):
            pieces = text.split("/", 4)
            distro = os.environ.get("WSL_DISTRO_NAME")
            if distro and pieces[3].lower() != distro.lower():
                raise ValueError("The selected UNC path belongs to a different WSL worker.")
            text = "/" + pieces[4] if len(pieces) == 5 else "/"
        elif len(text) > 2 and text[1:3] == ":/":
            text = "/mnt/" + text[0].lower() + text[2:]
    path = Path(text).expanduser()
    if not path.is_absolute():
        raise ValueError("Choose an absolute worker path, not a browser-computer path.")
    return path.resolve()


def installation(main_path, forbidden=()):
    main = normal_path(main_path)
    root = main.parent
    for scope in forbidden:
        if root.is_relative_to(Path(scope).resolve()):
            raise ValueError("Install COMSALT outside the MSL checkout and its worktrees; its program files cannot be bundled or exported.")
    if not main.is_file():
        raise ValueError(f"COMSALT entrypoint does not exist on this worker: {main}")
    known = json.loads(Path(__file__).with_name("comsalt_supported_sources.json").read_text())
    if main.name != "COMSALT_main.m":
        raise ValueError("This adapter supports the supplied COMSALT_main.m interface. The selected main.m needs an interface adapter before execution.")
    actual = {}
    variant = known["variant"]
    for name, expected in known["files"].items():
        path = root / name
        if path.is_symlink() or not path.is_file() or path.stat().st_size > 2_097_152:
            raise ValueError(f"The complete supported distribution is required; missing/unsafe file: {name}")
        actual[name] = sha(path)
        if name == "COMSALT_main.m" and actual[name] == known.get("original_v114_main_sha256"):
            variant = "v1.14 (native output compatibility staged as v1.14R)"
        elif actual[name] != expected:
            raise ValueError(f"Unsupported COMSALT content in {name}. Select v1.14R or qualify the changed distribution; a matching folder name is insufficient.")
    # Additional MATLAB helpers could shadow dependencies in the working folder.
    if {p.name for p in root.glob("*.m")} != set(actual):
        raise ValueError("The COMSALT folder contains unexpected MATLAB programs; select the complete unmodified supported distribution.")
    return {"main_path": str(main), "directory": str(root), "variant": variant,
            "files": actual, "program_sha256": hashlib.sha256(json.dumps(actual, sort_keys=True).encode()).hexdigest(),
            "adapter": ADAPTER, "external_program": True}


def windows_path(path):
    return subprocess.check_output(["wslpath", "-w", str(path)], text=True, timeout=10).strip()


def _ps(text):
    return "'" + str(text).replace("'", "''") + "'"


def matlab_command(command):
    if not isinstance(command, str) or not command.strip():
        raise ValueError("MATLAB was not found. Install MATLAB on this worker and choose its executable.")
    found = shutil.which(command) if not Path(command).is_absolute() and "\\" not in command else command
    if not found:
        raise ValueError("MATLAB command was not found on this worker.")
    path = normal_path(found)
    if not path.is_file() or (not path.name.lower().endswith(".exe") and not os.access(path, os.X_OK)):
        raise ValueError("The selected MATLAB command is not an executable file.")
    return str(path)


def run_matlab(command, work, expression, *, wall_s, cancel_path=None, max_bytes=67_108_864, max_memory_bytes=None):
    """Own and reap this MATLAB process only. Windows uses its own finite guard.

    A job-owned cancellation file reaches the Windows supervisor even when the
    browser/service disconnects. PID, creation ticks and executable are checked
    before signalling a Windows process tree. Linux children remain owned by
    their Popen handle. No name-wide kill is used.
    """
    work = Path(work)
    command = matlab_command(command)
    wall_s = float(wall_s)
    if not math.isfinite(wall_s) or wall_s <= 0:
        raise ValueError("MATLAB wall allowance must be finite and positive.")
    cancel_path = Path(cancel_path) if cancel_path else work / "cancel.request"
    local_stop = work / "call-stop.request"
    receipt = work / "matlab.receipt.json"
    if Path(command).suffix.lower() == ".exe" and os.name != "nt":
        if not POWERSHELL.is_file():
            raise ValueError("Windows MATLAB from WSL requires the worker's PowerShell process supervisor.")
        args = ["-wait", "-singleCompThread", "-noFigureWindows", "-sd", windows_path(work), "-batch", expression]
        exe = windows_path(command)
        # The expression/path are MSL-generated values; never a shell string.
        native_args = subprocess.list2cmdline(args)
        script = rf"""
$ErrorActionPreference='Stop'
$exe={_ps(exe)}
$receipt={_ps(windows_path(receipt))}
$cancel={_ps(windows_path(cancel_path))}
$localStop={_ps(windows_path(local_stop))}
$work={_ps(windows_path(work))}
$p=New-Object System.Diagnostics.Process
$p.StartInfo.FileName=$exe
$p.StartInfo.Arguments={_ps(native_args)}
$p.StartInfo.WorkingDirectory=$work
$p.StartInfo.UseShellExecute=$false
$p.StartInfo.CreateNoWindow=$true
$p.StartInfo.RedirectStandardOutput=$true
$p.StartInfo.RedirectStandardError=$true
$out=[IO.File]::Open({_ps(windows_path(work/'matlab.stdout.txt'))},[IO.FileMode]::CreateNew)
$err=[IO.File]::Open({_ps(windows_path(work/'matlab.stderr.txt'))},[IO.FileMode]::CreateNew)
$code=125
$started=$false
$ot=$null;$et=$null
function Stop-OwnedMatlab {{
 if($started -and -not $p.HasExited) {{
  $live=[Diagnostics.Process]::GetProcessById($p.Id)
  if(($live.StartTime.ToUniversalTime().Ticks -ne $ticks) -or ($live.MainModule.FileName -ne $exe)) {{throw 'MATLAB process ownership changed; refusing signal'}}
  & "$env:SystemRoot\System32\taskkill.exe" /PID $p.Id /T /F | Out-Null
  if($LASTEXITCODE -ne 0 -and -not $p.HasExited) {{throw 'Owned MATLAB termination failed'}}
  if(-not $p.WaitForExit(15000)) {{throw 'Owned MATLAB did not exit'}}
 }}
}}
try {{
 if(-not $p.Start()) {{throw 'Could not start MATLAB'}}
 $started=$true
 $ticks=$p.StartTime.ToUniversalTime().Ticks
 $r=[ordered]@{{pid=$p.Id;start_ticks=$ticks;executable=$exe;state='running';wall_s={wall_s:.17g};started_utc=[DateTime]::UtcNow.ToString('o')}}
 [IO.File]::WriteAllText($receipt,($r|ConvertTo-Json),[Text.UTF8Encoding]::new($false))
 $ot=$p.StandardOutput.BaseStream.CopyToAsync($out)
 $et=$p.StandardError.BaseStream.CopyToAsync($err)
 $clock=[Diagnostics.Stopwatch]::StartNew()
 while(-not $p.WaitForExit(250)) {{
  $stop=$null
  if([IO.File]::Exists($cancel)) {{$stop='cancelled'}}
  if([IO.File]::Exists($localStop)) {{$stop='supervisor_stop'}}
  if($clock.Elapsed.TotalSeconds -ge {wall_s:.17g}) {{$stop='wall_limit'}}
  $bytes=(Get-ChildItem -LiteralPath $work -File -Recurse -ErrorAction SilentlyContinue|Measure-Object -Property Length -Sum).Sum
  if($bytes -gt {int(max_bytes)}) {{$stop='output_limit'}}
  if(-not $p.HasExited) {{
   $tree=Get-CimInstance Win32_Process -Property ProcessId,ParentProcessId -OperationTimeoutSec 2
   $ids=New-Object 'System.Collections.Generic.HashSet[int]'
   [void]$ids.Add($p.Id)
   do {{
    $added=$false
    foreach($row in $tree) {{if($ids.Contains([int]$row.ParentProcessId) -and -not $ids.Contains([int]$row.ProcessId)) {{[void]$ids.Add([int]$row.ProcessId);$added=$true}}}}
   }} while($added)
   $rss=[long]0
   foreach($ownedId in $ids) {{
    try {{$owned=[Diagnostics.Process]::GetProcessById($ownedId);$rss+=$owned.WorkingSet64}} catch [ArgumentException] {{}} catch [InvalidOperationException] {{}}
   }}
   $r.sampled_tree_rss_bytes=$rss
   $r.memory_basis='sum of owned process-tree working sets; shared pages can be counted more than once'
   if($rss -gt {int(max_memory_bytes) if max_memory_bytes else 2**63-1}) {{$stop='sampled_matlab_rss_limit'}}
  }}
  if($stop) {{
   Stop-OwnedMatlab
   $r.state=$stop;$code=124;break
  }}
 }}
 if($p.HasExited -and $r.state -eq 'running') {{$p.WaitForExit();$code=$p.ExitCode;$r.state='exited'}}
 $r.returncode=$code;$r.finished_utc=[DateTime]::UtcNow.ToString('o')
 [IO.File]::WriteAllText($receipt,($r|ConvertTo-Json),[Text.UTF8Encoding]::new($false))
}} catch {{
 $code=125
 if($started) {{$r.state='supervisor_error';$r.error=$_.Exception.Message}}
}} finally {{
 Stop-OwnedMatlab
 $r.output_drain='complete'
 foreach($task in @($ot,$et)) {{
  if($null -ne $task) {{
   try {{if(-not $task.Wait(10000)) {{$r.output_drain='incomplete';$code=125}}}} catch {{$r.output_drain='incomplete';$code=125}}
  }}
 }}
 if($started) {{
  $r.returncode=$code;$r.finished_utc=[DateTime]::UtcNow.ToString('o')
  [IO.File]::WriteAllText($receipt,($r|ConvertTo-Json),[Text.UTF8Encoding]::new($false))
 }}
 $out.Dispose();$err.Dispose();$p.Dispose()
}}
exit $code
"""
        (work / "matlab.supervisor.ps1").write_text(script)
        argv = [str(POWERSHELL), "-NoProfile", "-NonInteractive", "-EncodedCommand", base64.b64encode(script.encode("utf-16le")).decode()]
    else:
        argv = [command, "-singleCompThread", "-noFigureWindows", "-batch", expression]
    started = time.monotonic()
    with (work / "supervisor.stdout.txt").open("xb") as out, (work / "supervisor.stderr.txt").open("xb") as err:
        process = subprocess.Popen(argv, cwd=work, stdout=out, stderr=err, start_new_session=True)
        try:
            while process.poll() is None:
                cancelled = cancel_path.exists()
                total = tree_bytes(work)
                exceeded = time.monotonic() - started > wall_s or total > max_bytes
                if Path(command).suffix.lower() != ".exe" and (cancelled or exceeded):
                    os.killpg(process.pid, signal.SIGTERM)
                    try: process.wait(timeout=10)
                    except subprocess.TimeoutExpired: os.killpg(process.pid, signal.SIGKILL)
                    process.wait()
                    receipt.write_text(json.dumps({"state": "cancelled" if cancelled else "resource_limit", "returncode": process.returncode}))
                elif time.monotonic() - started > wall_s + 45:
                    local_stop.touch(exist_ok=True)
                    raise RuntimeError("The Windows supervisor exceeded its finite deadline; requesting an owned stop.")
                time.sleep(.25)
            code = process.wait()
        finally:
            if process.poll() is None:
                if Path(command).suffix.lower() == ".exe" and os.name != "nt":
                    local_stop.touch(exist_ok=True)
                    try: process.wait(timeout=40)
                    except subprocess.TimeoutExpired:
                        if receipt.exists():
                            try: windows_owned_process(json.loads(receipt.read_text(encoding="utf-8-sig")), stop=True)
                            except (OSError, ValueError): pass
                        try: process.wait(timeout=15)
                        except subprocess.TimeoutExpired:
                            raise RuntimeError("Owned Windows stop could not be confirmed; retained process identity blocks duplicate work.")
                else:
                    os.killpg(process.pid, signal.SIGTERM)
                    try: process.wait(timeout=10)
                    except subprocess.TimeoutExpired: os.killpg(process.pid, signal.SIGKILL); process.wait()
    return {"returncode": code, "elapsed_s": time.monotonic() - started,
            "receipt": json.loads(receipt.read_text(encoding="utf-8-sig")) if receipt.exists() else {"state": "exited", "returncode": code}}


def windows_owned_process(receipt, *, stop=False):
    """Query/stop only the exact recorded Windows PID/creation/executable tuple.

    Returns None on an unavailable identity check; that is never treated as
    proof of exit. No name-wide signalling or guessed PID is used.
    """
    try:
        pid, ticks, executable = int(receipt["pid"]), int(receipt["start_ticks"]), receipt["executable"]
        if pid <= 0 or ticks <= 0 or not isinstance(executable, str): return None
        script = rf"""$ErrorActionPreference='Stop'
try {{ $p=[Diagnostics.Process]::GetProcessById({pid}) }} catch [ArgumentException] {{ Write-Output 'false';exit 0 }}
if($p.StartTime.ToUniversalTime().Ticks -ne {ticks} -or $p.MainModule.FileName -ne {_ps(executable)}) {{Write-Output 'false';exit 0}}
if({_ps('stop' if stop else 'query')} -eq 'stop') {{
 & "$env:SystemRoot\System32\taskkill.exe" /PID $p.Id /T /F | Out-Null
 if($LASTEXITCODE -ne 0 -and -not $p.HasExited) {{throw 'Owned process stop failed'}}
 if(-not $p.WaitForExit(15000)) {{throw 'Owned process did not exit'}}
 Write-Output 'false'
}} else {{Write-Output 'true'}}
"""
        completed = subprocess.run([str(POWERSHELL), "-NoProfile", "-NonInteractive", "-EncodedCommand", base64.b64encode(script.encode("utf-16le")).decode()],
                                   stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=25)
        if completed.returncode: return None
        text = completed.stdout.decode("utf-8-sig").strip().lower()
        return True if text == "true" else False if text == "false" else None
    except (OSError, ValueError, KeyError, subprocess.SubprocessError):
        return None


def stage_program(source, work, request):
    """Create only an EXTERNAL job working copy; never change the installation.

    The two input adapters are explicit and hashed: an exact discrete PSD and
    selecting the turbulence argument in the author's own threshold helper.
    They retain the threshold iteration and the existing material/roughness
    mapping previously used by the MAPLE comparison workflow.
    """
    work, original = Path(work), Path(source["directory"])
    if any(sha(original / n) != h for n, h in source["files"].items()):
        raise ValueError("The external COMSALT installation changed after request preparation.")
    work.mkdir(exist_ok=False, parents=True)
    for name in source["files"]:
        shutil.copyfile(original / name, work / name)
    if (any(sha(work / n) != expected for n, expected in source["files"].items())
            or any(sha(original / n) != expected for n, expected in source["files"].items())):
        raise ValueError("COMSALT source changed while staging; no reference call was launched.")
    known = json.loads(Path(__file__).with_name("comsalt_supported_sources.json").read_text())
    if source["files"]["COMSALT_main.m"] == known.get("original_v114_main_sha256"):
        # Exactly the accepted v1.14R output-only fix, byte checked. The
        # original download stays intact; no integration code is changed.
        main = work / "COMSALT_main.m"; data = main.read_bytes()
        old = b"floor(d/(2*delta_z_acc)+1)"
        if data.count(old) != 2: raise ValueError("Original COMSALT output-loop interface changed.")
        main.write_bytes(data.replace(old, b"floor(min(d(:))/(2*delta_z_acc)+1)"))
        if sha(main) != known["files"]["COMSALT_main.m"]:
            raise ValueError("Output compatibility adapter did not reproduce the supported v1.14R source exactly.")
    rows = request["grains"]
    diameters = [float(r["diameter_um"]) * 1e-6 for r in rows]
    if len(rows) == 1 and diameters[0] in (1., 2., 3., 4.):
        raise ValueError("This monodisperse size collides with COMSALT's named PSD selectors; it is not supported by the scalar-size interface.")
    fractions = [float(r["mass_fraction"]) for r in rows]
    if any(float(r["particle_density_kg_m3"]) != 2650. for r in rows):
        raise ValueError("This COMSALT distribution fixes particle density at 2650 kg/m³; another density needs a qualified native input extension.")
    vector = lambda xs: " ".join(format(x, ".17g") for x in xs)
    mean = sum(d * f for d, f in zip(diameters, fractions, strict=True))
    if len(rows) > 1:
        (work / "PSD_Bagnold.m").write_text(
            "function [total_part_no,total_d,d_mean,total_mass_fraction]=PSD_Bagnold\n"
            "% MSL input adapter: exact requested discrete bed mass fractions.\n"
            f"total_d=[{vector(diameters)}];\ntotal_mass_fraction=[{vector(fractions)}];\nd_mean={mean:.17g};\n"
            "total_part_no=numel(total_d);\nend\n")
    helper = work / "findImpThr.m"
    text = helper.read_bytes().decode("utf-8")
    signature = "function [u_fr_thr,z50_avg] = findImpThr (t_max, psd_flag, u_fr_thr, spare)"
    switch = "turbulence = 1; %switch for turbulence"
    if text.count(signature) != 1 or text.count(switch) != 1:
        raise ValueError("The supported threshold helper interface changed.")
    helper.write_bytes(text.replace(signature, signature[:-1] + ", turbulence)").replace(switch, "% turbulence supplied explicitly by MSL").encode("utf-8"))
    manifest = {"original_files": source["files"], "working_files": {n: sha(work / n) for n in source["files"]},
                "adapter": ADAPTER, "turbulence": request["turbulence"],
                "mapping": "exact discrete equal-density bed mass fractions; d_mean=mass-weighted mean; native d_mean/30 roughness; native fixed material/environment",
                "original_installation_modified": False}
    (work / "input_adapters.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return {"diameter_m": diameters, "bed_mass_fraction": fractions, "characteristic_diameter_m": mean,
            "psd_flag": diameters[0] if len(rows) == 1 else 2, "manifest": manifest}


def write_driver(work, values):
    """A MATLAB function caller and JSON reader/writer, with no solver code."""
    work = Path(work)
    (work / "input.json").write_text(json.dumps(values, allow_nan=False) + "\n")
    code = r"""try
 cfg=jsondecode(fileread('input.json'));
 assert(strcmp(version,cfg.matlab_version),'MATLAB version changed after preparation');
 rng(cfg.seed,'twister');set(0,'defaultfigurevisible','off');
 if strcmp(cfg.mode,'threshold')
  [uit,z50]=findImpThr(cfg.t_max_s,cfg.psd_flag,cfg.threshold_initial_m_s,0,cfg.turbulence);
  values=struct('impact_threshold_m_s',uit,'z50_m',z50);
 else
  cells=cell(1,13);
  [cells{:}]=COMSALT_main(cfg.t_max_s,cfg.flux_dt_s,cfg.height_step_m,cfg.wind_m_s,cfg.psd_flag,cfg.impact_threshold_m_s,'_msl',[0,cfg.turbulence],0);
  names={'z50_m','z50_mass_m','impact_speed_m_s','impact_angle_deg','horizontal_speed_m_s','z0s_m','surface_shear_speed_m_s','log_ejecta','mass_kg_m2','massflux_kg_m_s','hop_length_m','delVx_m_s','iterations'};
  values=cell2struct(cells,names,2);
 end
 global rho_p rho mu g z0;
 physical=struct('particle_density_kg_m3',rho_p,'air_density_kg_m3',rho,'dynamic_viscosity_pa_s',mu,'gravity_m_s2',g,'roughness_m',z0);
 fid=fopen('result.json','wt');assert(fid>=0);fprintf(fid,'%s\n',jsonencode(struct('settings',cfg,'values',values,'physical',physical,'matlab_version',version)));fclose(fid);
catch failure
 disp(getReport(failure,'extended'));exit(1);
end
"""
    (work / "msl_driver.m").write_text(code)
