Follow up your exact original review session a623e55b-2a1f-486c-80a2-cf6c6761c1dc.
SOURCE ONLY, read-only tools Read/Glob/Grep in this new bounded cwd. No execution,
shell, datasets, outside paths, agents or mutations. The original four-file
native backport and MASY product source are unchanged and already source-
acceptable per your review. Physical checks now passed: all30original arrays,
all49complete native payload arrays equal the retained old wind2 checkpoint
bitwise; all seven physical metadata sections equal old; a separate process
cold-reopened the new checkpoint with metadata/payloads exact; zero prior wind
blocks or water steps executed.25nativeCPU and13MASY checks pass; both actual
GPU controls pass. Those are Codex execution findings, not your own tests.

Review only the D1 launcher correction. launch_water2_before_review_fix.py is
the submitted preimage. launch_water2.py is the corrected source. The script
has been put behind main() so its actual guard functions can be tested without
ever executing GPU work. validate_checkpoint now uses the real strict canonical
read_restart and explicitly requires cursor3, exact accepted wind1/water1/wind2
prefix, boundary role, original end-wind2 clock, donor limiter, the selected
source-lock/input hashes and actual epoch kind legacy_wind2_recovery. main calls
it BEFORE bootstrap_spec/os.execve. validate_evidence refuses empty/missing/
duplicate roles, and requires named physical_recovery, independent_review,
source_audit, native_cpu, native_cuda, saved_failure_gpu and masy_checks entries;
every referenced file hash is checked. External acceptance itself remains hash-
bound. No old checkpoint can be silently relabelled or replay prefix transport.

test_launch_guard.py executes the actual helpers on canonical synthetic valid
envelopes at cursors0,1,2,3; wrong limiter/epoch/lock/input; empty/missing/
duplicate/changed evidence. Codex result:3tests and8parameterized subtests pass.
Its fixture/helper sources are here as paired_restart.py and
restart_test_fixtures.py for inspection (the actual test runs in the task tree;
the relocated review packet is source-only and need not be runnable).

Confirm whether D1 and the empty-evidence observation are resolved. Identify
any confirmed remaining defect in this bounded change, or conclude ACCEPT
for the corrected launcher and original already-reviewed bounded implementation.
Do not broaden this into a new solver/default/restart-migration program or require
new user approval for already authorized donor/restart behavior. Report only;
leave all files untouched.
