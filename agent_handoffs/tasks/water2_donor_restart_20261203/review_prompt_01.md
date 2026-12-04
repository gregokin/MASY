Independently review the SOURCE-ONLY packet in cwd. Read facts.md and
candidate_source_audit.json first. You are a reviewer, not an implementation
writer. Allowed tools Read/Glob/Grep only, no shell, execution, network, agents,
outside paths, datasets or saved simulation arrays/logs. Report here in your
final answer; do not edit. No files in this packet are simulation payloads.

Task: original-pair Dense CUDA water2 restart with native donor limiting on.
Native baseline is0ebbb9a, MAPLE stays its originalc4b/f4e4 immutable runtime.
Read native_baseline versus native files for the actual four-file backport;
other native files are unchanged callers/contracts. Verify conservation/flux
ownership, preservation of default-off behavior and kernels, memory-admission
atomicity including warm host checks, packet reuse without extra GPU downloads,
and supported Dense versus refused Windowed behavior. Relevant tests are in
native/tests (author tests18passed, extended original seven state tests pending
in the facts at packet assembly). Do not infer new physical laws, defaults,
implicit-pressure/Method5 support or broad native restart migration authority.

Substantive Codex implementation to review independently:
- masy/src/masy/paired_terrain_runner.py adds the explicit off/donor CLI option,
  uses a separately pinned wind/restart source profile, passes the chosen
  native HydraulicControl, and binds donor into the new restart identity/setup.
- paired_donor_restart_wind.py is a new named content-pinned profile; historical
  paired_restart_wind and sequential pins are unchanged. No caller may select
  arbitrary unknown or future package digests.
- masy/tests/test_paired_restart.py checks old source pin and refusal to load
  an off checkpoint under a donor identity. Thirteen affected MASY tests pass.
- controls/prepare_runtime.py freezes an explicitly selected original source
  pair plus the isolated donor backport as a checkpoint-only qualification;
  no old lock or running source is overwritten. Original native case/soil/
  outlets/recovery/checkpoint functions stay strict and owning.
- controls/launch_water2.py requires externally hashed physical+independent
  acceptance/evidence, rechecks immutable sources/inputs/checkpoint and restarts
  the new donor-bound accepted end-wind2 checkpoint. Only water2 may run, with
  detailed diagnostics and native clocks unchanged. Existing independently
  accepted per-event supervisor and prefix adapter are reused unchanged, with
  only water2 remaining and its own40h allowance; nothing is silently extended.
- controls/check_worker.py checks the isolated source candidate on the exact
  immutable original MAPLE placement, keeping simulation payloads local. This
  development-check placement is visibly distinct from frozen new run authority.

Actual original-wind2 recovery will use the existing explicit historical import
into a NEW source-bound epoch, compare every physical array and new native
payload against the retained old wind2 native checkpoint, then cold-reopen in a
fresh process and compare again. It executes no prefix transport. Native active-
water inspection is NOT a restart. Historical missing prefix audits/counters
stay missing; water2 is restarted at its beginning, not advertised as continued
from the failed recession. The new full storm has NOT yet been accepted/run.

Identify concrete confirmed correctness/ownership/restart/back-end/security
defects with file+function, trigger, severity and bounded remedy. Distinguish
such defects from already declared limits or suggestions outside this task.
Do not broaden scope because newer upstream solver/default work exists.
Conclude ACCEPT or CHANGES REQUIRED for this bounded source implementation,
conditional on the planned physical recovery checks passing. Review should
not require invented human approval: the user authorized donor and restart.
