# Independent source-only review of the shallow fixed-bed experiment

Read REQUIREMENTS.md and the candidate owning-SYRUP and MASY sources in this
packet. The previous source author stopped after a usage limit; Codex completed
the native boundary extension and new wrapper profile. You are a fresh
independent reviewer. Read-only tools only: do not execute code, use shell or
agents, install, change files, browse outside this packet or commit. No saved
model payloads or actual terrain/forcing datasets are included or authorized.

Return a verdict ACCEPT or CHANGES REQUIRED with concrete file/line findings,
triggering paths, practical effects and severity. Confirmed correctness defects
block acceptance; don't broaden scope or invent a new scientific law. Separate
unverified hardware/science/performance from actual defects. The source-only
verification summary describes checks executed by Codex, not tests you ran.

The user explicitly approved all three scientific choices for a new, bare,
initially 5 cm sediment cover over a mechanically nonerodible relief-following
base: (1) existing gravity rule drains above-field-capacity water as a one-way
separately accounted basal loss under positive cover; (2) exposed bed keeps
existing zero infiltration; (3) retain GPU1 fixed diffusion coefficients from
the nominal equal-layer mapping, documenting that this is not generally the
donor-depth law for partial layers. No groundwater return, bare-base leakage,
extra soil, E/T, water reset, changed runoff law or copied physics is authorized.

Review especially:

- Explicit `open_through_base` selection across NumPy, compiled Numba and CUDA
  preparation, geometry views, native configuration, geometry equivalence,
  refresh, held contexts and physical boundary checkpoints. New mode opens for
  D>0; D==0 remains closed with zero storage/intake. Legacy open only at D>H
  (strict) and closed meanings/results/parameter fingerprints must remain.
- Partial geometry uses actual theta*h capacities. Existing shared gravity is
  reused; zero slots can carry nominal-interface bookkeeping to ONE export,
  without stored water or new travel time. Complete exposure returns displaced
  inventory to the surface; remaining cover can export above new FC.
- No dropped water/history, duplicated bottom export, mutable-parent corruption,
  source guard weakening, per-step hot transfers or unbounded volume scans.
- New explicitly typed shallow WTW input/profile: exact declared soil controls,
  the same genuine three-event schedule with final wind completion/handoff and
  capacity-return recession. Old profiles retain both full-depth guards. Guard
  hooks select native options; there is no wrapper water debit or fake depth.
- The new source-pinned wind adapter binds only the new exact SYRUP package
  digest while retaining current MAPLE pins and all historical source adapters.
  Native execution methods remain inherited. Source-pair qualification on the
  committed immutable public cold path is still required after source review.
- Restart binds profile/input/soil policy/native config and unchanged sequence
  digest; reject mixed old/full/shallow families. Cursor0..3; fresh after-water1
  restart must run only wind2, account full prefix once and preserve physical
  state/clocks. Full native coupled restart is pending, not claimed from units.
- Task-only initialization/input/runtime helpers and source-only delayed review
  waiter: bounded, actual scoped source manifests, no existing-job changes or
  implicit model launches. Review waiter only waits, invokes one bounded review
  and queues continuation to the already authorized thread. It owns no model.

The new full experiment may run on the separately authorized free GPU0 only
after independent source acceptance, committed source locking, genuine public
short 3-event and fresh restart comparison, and genuine full-domain preflight.
Production keeps the real unchanged 40h PER EVENT guard via the already
accepted three-event supervisor adapter. Existing GPU1 scenarios and old locks
are preserved. Source publication excludes all actual datasets/results.

Return your full review as text in the CLI result. Do not write a report file.
