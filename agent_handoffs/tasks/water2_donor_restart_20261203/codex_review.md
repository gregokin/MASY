# Accepted bounded donor restart

User explicitly selects native donor limiting for water2 and permits restart
from original wind2. The stopped active-water dump remains diagnostic only.
This implementation uses the already qualified explicit wind2 recovery into
a new source-bound epoch; it does not relabel the old off checkpoint or pretend
to resume its incomplete active recession. No earlier transport replays.

Claude authored the minimal PondEvent/PondHydraulics/floating-vertical admission
backport in a source-only copy of SYRUP 0ebbb9a. Codex inspected the actual diffs
and callers and added two bounded corrections: keep the separate donor host
allowance on warm admissions, and reuse the existing downloaded CUDA packet
for donor diagnostics. The latter metadata pattern is from the accepted native
GPU candidate. Exactly four production files differ; every CUDA string literal,
the floating physical-step AST and all other original runtime files are exact.
No copied kernel or new hydraulic law was introduced. Original off defaults,
old source pins, soil, MAPLE, outlets, numerical bounds and completion rules stay
unchanged. Windowed donor remains refused.

Codex added the explicit donor option, separate source-pinned wind profile and
donor checkpoint identity to MASY. The actual recovered original case and its
new checkpoint were compared with the retained old native checkpoint, then
reopened in a separate process: all 30historical arrays, all 49native arrays and
all seven physical metadata sections are exact. No prefix wind block or water
step ran. The new immutable runtime uses MASY 5e45a1f, SYRUP b1df925, native
package 53b5e09a and original MAPLE c4b, with lock 5d6a1bd9.

Independent source review: session a623e55b-2a1f-486c-80a2-cf6c6761c1dc,
293.455s, exit0/reaped. Native and MASY product source accepted; one medium
finding D1 requested a direct no-prefix-replay launcher check. Codex fixed it
through the actual canonical read_restart: require cursor 3, exact prefix and
wind2 clock, donor, new epoch and source/input hashes before bootstrap. Named
physical/review/test evidence is mandatory. Three tests plus eight subtests
pass. Exact-session follow-up951994b0-f4f1-4505-993b-efd0b22ff413 accepted the
correction after 32.011s; exit0/reaped. No unresolved correctness finding remains.

Other observations are bounded limits: no wet-interevent path is exercised;
this qualification covers the tested Dense CPU/CUDA controls and original
Dense CUDA terrain case, not every admissible case or Windowed. Existing
memory/whole-storm/scientific limits remain. Missing historical prefix audits
remain labelled; water1 used historical off and retried water2 uses donor.
The full new water2 event was not complete at source acceptance.

The first publication attempt executed nothing: automatic review required
remote ownership evidence. Read-only checks confirmed authenticated GitHub
user gregokin owns gregokin/MASY and gregokin/SYRUP with ADMIN permission.
The same scoped push then succeeded; both exact accepted branch heads were
independently read back. No main checkout or unrelated job was changed.
All model payloads stayed local; Claude received source and findings only.
