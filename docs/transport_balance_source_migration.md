# Explicit pond-transport numerical continuation

The new entrypoints are `masy.paired_transport_balance_wtw_runner:main` and
`:qualification_main`, profile `masy.paired_transport_balance_wtw_runner.cuda.v1`.
They use the same shallow wind-loss input and three-event sequence schemas,
physical controls, wind forcing, rainfall, soil laws and exactly-once loss/export
accounting as the original case. They reuse actual MAPLE and SYRUP functions.
The existing Tiny profile, adapter and native pin remain unchanged.

Production and qualification both bind the explicitly authorized physical GPU0,
`GPU-5c8bd3d4-2885-82c6-a0f0-ad2b7f87b871`, logical device 0. Purpose remains an
explicit, separately checked identity field; a qualification artifact cannot be
silently adopted as production. The complete native package digest is recorded
in `paired_transport_balance_wtw_wind.SYRUP_PACKAGE_SHA256` and the frozen source
manifest. An absent or invalid release pin refuses execution. A pin is source
identity, not evidence of physical or scientific validation.

Explicit `--migration` plus its external SHA and `--checkpoint-only` authenticates
the original saved wind-1 envelope from MASY d919/native800b and original native
package 39b04d8a…, then calls the single owning native source-migration API.
The exact source whitelist retains the two earlier tiny-soil numerical files and
adds only the reviewed pond-transport repair and the declared migration module.
No ordinary loader, lifecycle validator or broad ignore-source option is used.
The default shared `read_spec` still accepts only the old Tiny patch. The new
runner selects the closed `pond_transport_balance_20261211` policy; unknown or
mixed profile/patch markers refuse.

The original completed first wind is never replayed. Migration preserves all 49
raw native array members/headers and every physical head, history, water, routing,
bed and fixed-base field. Only the already declared authenticated kernel-code
leaf may change, with its explicit old/new descriptor hashes recorded. The old
source/artifact/receipt chain stays immutable. Full-prefix clocks, accepted wind
cursor, Fraction exports and the wind erosion water-loss ledger are retained;
no loss, rainfall, export or deposition is applied twice. No diagnostic frame or
event is added during migration. A new checkpoint is genuinely restored/saved
and normally cold-read under its new source/profile identity before continuation.

Ordinary `--restart-from` remains strict about source, profile, purpose, device,
inputs, schedule and native authority. It never retags an old result or migrates
automatically. Continuation resumes water1 and then wind2 at the accepted wind-1
clock, with unchanged forcing and native event completion/recession behavior.
Dry wind remains the documented approximation even over wet soil or ponding;
the repair adds no moisture-dependent wind threshold and resets no water.

MASY contains no packet or water physics. The native numerical repair must be
independently reviewed and qualified on actual CPU/CUDA component cases, fresh
short WTW/restart, original full handoff migration/readback and continuation.
The earlier migration-only source-equivalence argument does not replace physical
testing after a transport hotpath changes. Synthetic wrapper tests use explicit
native mocks and provide no model or CUDA capability. Tolerances, physical mass
floors, solver/parameter changes and model completion claims are outside this
wrapper change.
