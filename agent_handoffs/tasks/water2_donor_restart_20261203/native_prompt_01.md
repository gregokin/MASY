# Bounded donor admission backport for original MASY water2 restart

You are the sole writer of SOURCE-ONLY native_author, based exactly on SYRUP
0ebbb9a7c2e4278ed9e46f8e04e69878f4a50e53. User explicitly asks to run water2
with donor limiting on, permitting restart from the saved end of wind2. The
SYRUP developer independently accepted the Dense CPU/CUDA/layered donor opt-in
in package47b8b5a7. Its source-only reference files are in reviewed_reference/.
That newer pair lacks the original irregular-grid/supplied-final/restart
interfaces. Preserve the original MAPLE, soil, outlets and native restart
interfaces here. Another writer owns /home/okin/SYRUP publication: never touch
or read outside this source-only directory. No datasets, saved arrays, model
logs, shell, subprocess, agents, Git, environment changes, GPU or test execution.

Implement the MINIMAL donor opt-in admission/memory backport in these three
production files ONLY:
- src/maple_syrup/pond_event.py
- src/maple_syrup/pond_hydraulics.py
- src/maple_syrup/floating_pond.py

Keep historical defaults EXPLICITLY unchanged (limiter off); Codex will select
HydraulicControl(limiter='donor', friction_treatment='implicit_quadratic') for
the new named restart experiment. This is a run-specific compatibility branch,
not reversal or adoption of the developer's current default-publication work.
Keep all physical kernels byte exact: existing Cpu/Numba/Cuda surface routers
ALREADY implement the conservative aggregate donor cap and consistent face
flux. No copied/new physics or unrelated implicit/Method5/damping features.

Requirements:
1. Permit validated HydraulicControl donor in Dense PondEvent and PondHydraulics;
   refuse Windowed plus donor before mutation, with an accurate typed reason.
   Preserve all CFL, min-dt, sediment/water conservation/completion controls.
2. Pass the actual hydraulic control to FloatingVertical.bind_shape. Bind/admit
   the selected local-inertial surface memory using its ACTUAL backend and
   limiter. Preserve the historical off bound as a floor, default-off numbers
   and numerical behavior. A same-shape donor-after-off bind must read/admit
   the donor requirement, never early-return under the old off reservation;
   off-after-donor may not shrink the reservation. Publish shape/binding/budget
   fields only AFTER successful separate host/device admission, so an ordinary
   refusal can be retried atomically. Existing CUDA _read_and_admit needs an
   optional host bound if selected donor adds a host packet/object allowance.
   Use the native estimator/constants and existing composed quota helper,
   not copied byte constants. Inspect callers and vertical CUDA initialization.
3. Expose accepted donor activity counts/limited volume in step metrics only
   for explicit donor, from existing accepted.step fields (no new array device
   download). Preserve limiter-off metadata/numerics as far as possible.
4. Update only relevant stale donor-off refusal/comment/docstrings in the
   three scoped files. Do not relax historical source/kernel/storage guards,
   serializers, identities or native accepted-boundary checkpoint validation.
5. Add a focused tests/masy_donor_compat/test_admission.py (new directory),
   using genuine existing native fixtures if useful, covering validated Dense
   admission/Windowed refusal and failed-composed-admission retry/order behavior.
   If a tiny genuine native cap+continuation test can reuse the existing bed
   helpers, include it; do not fabricate completion or mock water physics.
   Codex independently runs tests and actual saved-state GPU verification.

Deliver an implementation report at implementation_report.md with exact changed
files, reasons, callers, default preservation, memory semantics, proposed checks
and any unresolved concern. Do not claim tests ran; execution is forbidden.
Do not commit. Finish bounded work and stop. Ordinary engineering choices are
authorized; donor use itself is the user's scientific/numerical choice.
