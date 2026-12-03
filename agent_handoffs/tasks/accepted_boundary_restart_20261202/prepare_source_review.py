"""Prepare an exact source-only final review; never include model payloads."""
from pathlib import Path
import shutil,json,hashlib,subprocess
T=Path(__file__).resolve().parent;ROOT=Path('/home/okin/MASY');NATIVE=T/'syrup_worktree'
W=T/'final_review_author';W.mkdir()
selected={}
def put(src,relative):
 src=Path(src);dst=W/relative;dst.parent.mkdir(parents=True,exist_ok=True)
 if not src.is_file() or src.is_symlink():raise ValueError('plain source file required: '+str(src))
 raw=src.read_bytes();dst.write_bytes(raw);dst.chmod(0o444)
 selected[str(src)]={'submitted':str(dst),'sha256':hashlib.sha256(raw).hexdigest(),'bytes':len(raw)}
masy=['paired_restart.py','paired_legacy_recovery.py','paired_restart_wind.py','paired_terrain_runner.py','sequential_terrain_cuda.py','daily_terrain_cuda.py','daily_wind.py','gpu_contract.py','sequential_movies.py','triplet_terrain_runtime.py','triplet_runtime.py','triplet_cuda_runtime.py','triplet_lock.py','water_diagnostics.py','runtime_binary_inventory.py']
native=['native_floating_soil.py','native_floating_soil_cuda.py','native_floating_recovery_cuda.py','floating_boundary_recovery_cuda.py','legacy_boundary_evidence_cuda.py','floating_boundary_checkpoint_cuda.py','floating_event_lifecycle.py','floating_event_lifecycle_cuda.py','floating_wind_handoff.py','floating_wind_handoff_cuda.py','floating_pond.py','floating_soil_layers.py','floating_soil_layers_cuda.py','floating_matrix_infiltration.py','floating_completion.py','floating_checkpoint_cuda.py','floating_boundary_outlets.py','pond_event.py','pond_network.py','pond_checkpoint.py','native_case_profile.py','sediment_bed.py']
for name in masy:put(ROOT/'src/masy'/name,'masy/'+name)
for name in native:put(NATIVE/'src/maple_syrup'/name,'syrup/'+name)
for name in ('conditional_review_and_run.py','launch_claude.py','launch_final_water.py','controls/restart_supervisor.py','test_restart_supervision.py','test_conditional_review.py','test_review_lifecycle.py','build_automatic_policy.py','prepare_source_review.py'):
 put(T/name,'orchestration/'+name)
for name in ('test_paired_restart.py','test_paired_sequence.py','test_water_diagnostics.py'):put(ROOT/'tests'/name,'tests/masy/'+name)
for name in ('test_native_floating_recovery_cpu.py','test_floating_boundary_recovery_cuda.py','test_floating_boundary_checkpoint_cuda.py','recovery_harness.py'):put(NATIVE/'tests/masy_recovery'/name,'tests/syrup/'+name)
put(ROOT/'docs/paired_terrain_runner.md','docs/paired_terrain_runner.md')
for repo,old,new,name in ((ROOT,'98b8f5d1402cf89cc56842e405bc34b4812462b0','347d4a1bfc9e084152ae43e82f5916beadaa8529','masy_source.patch'),(NATIVE,'d1fdd218010c81dd4cecf1c830c6f31adff6bd8c','370fbdcff518be1ae146adb45466d446f1d4ba69','native_source.patch')):
 raw=subprocess.check_output(['git','diff',old,new,'--','src','tests/masy_recovery','tests/test_paired_restart.py','docs/paired_terrain_runner.md'],cwd=repo)
 (W/name).write_bytes(raw)
summary='''Review scope: exact submitted complete source/design files only. No shell, execution, agent delegation, external directories, actual raster/forcing datasets, NPZ/Zarr/arrays, runtime locks or raw model logs. Files outside this workspace are prohibited even when a source string names them. Read-only tools Read/Glob/Grep. Do not edit anything.

User requires MASY restart at accepted event boundaries and specifically final water only from original saved end wind2; no prefix replay or physical-kernel changes. Original MAPLE c4b9343 and native SYRUP d1fdd218 physically locked; new native source0ebbb9a, native tests370fbdc, MASY source347d4a1. New native methods/profiles are explicit, preserving historical profile guards, defaults and old source-pair pins. The existing per-event supervisor source is provided as a source-only dependency; new remainder adapter changes only its own imported module instance.

Codex independently ran native soil recovery76CPU passed (2inapplicable skips), native checkpoint61host passed,14GPU passed (2small-harness profile skips), native recovery47GPU passed (1small-harness historical-clock skip), fresh-process next-native-water continuation45arrays/fullmetadata bitwise equal, and ACTUAL original wind2 recovery then an independent sealed-process checkpoint reload. Every historical physical array(30), every native file payload and physical metadata matched bitwise; exact clock, routing generation/outlets retained; no earlier physical transport or time integrated. MASY16tests passed. Eight orchestration controls passed including actual production guard config, real temporary-Git preservation of unrelated staging, strict review gate and local real-process cancellation/reaping fixtures. Actual model/library environment rechecked unchanged (Python,78package versions,228compiled-library hashes); no installations.

The legacy inspection snapshot never stored historical commit count or prefix native/export audits. An explicitly authenticated legacy migration starts a NEW metadata/accounting epoch with every physical field unchanged, and truthfully labels those missing historical values. It is not a general NPZ checkpoint reader and never fabricates a completion token or prefix budget. Future native checkpoints preserve all their fields exactly.

Prior defects were independently identified and corrected: raw parts/edited image accepted-role minting; post-factory integrity omitted real host fields behind cached hashes; file/evidence read races; source-only cancellation/reaping; full-roster supervisor rejection for a remaining-only run; unrelated staged work/plain git commit and moved-parent races. Check those corrections independently. New codec proof registries authorize only authenticated trusted file seals or unchanged live captures. Legacy accepted-evidence attestation is authenticated by externally supplied expected SHA and bound to every physical leaf, scalar, clock, configuration and carried routing; MASY independently authenticates original accepted-prefix/source inputs before producing it.

Conditional controller is source-only review once after the actually recorded reset (no early quota retry). Only an exact structured independent accept with ZERO findings plus Codex prior qualification permits exact accepted branch publication and final-water-only execution. All files/source parents/environment/inputs/checkpoint/receipt hashes must still match. Occupied selected GPU, any review/usage/error/finding or moved baseline stops. Native/current upstream checkouts and physics remain unchanged; no unknown version fallback. During a running model, cancellation forwards to the real guard pause/hold policy, keeps RAM/supervision and waits for real reaping; no model/guard timeout kill. The Claude source-only child has separate bounded termination/reaping.
'''
(W/'REVIEW_SCOPE.md').write_text(summary)
old=T.parent/'per_event_supervision_20261201/controls/supervisor.py';put(old,'orchestration/original_supervisor.py')
(T/'final_review_source_selection.json').write_text(json.dumps(selected,indent=2)+'\n')
print(json.dumps(dict(files=len(selected)+3,total_bytes=sum(p.stat().st_size for p in W.rglob('*') if p.is_file()),simulation_payloads_included=False)))
