Archived author report before Codex corrections and qualification. Final findings and acceptance are in codex_review.md and verification.md.

# Donor opt-in admission backport — implementation report

Source-only work on base SYRUP `0ebbb9a7c2e4278ed9e46f8e04e69878f4a50e53`. **Nothing was executed**: no tests, no
import check, no shell, no GPU. Every statement below about behaviour is from reading the source. Nothing was committed.

## Changed files (exact)

| File | Kind |
| --- | --- |
| `src/maple_syrup/pond_event.py` | production, edited |
| `src/maple_syrup/pond_hydraulics.py` | production, edited |
| `src/maple_syrup/floating_pond.py` | production, edited |
| `tests/masy_donor_compat/test_admission.py` | new test file (new directory) |
| `implementation_report.md` | this report |

No other file was written. `reviewed_reference/` was read only.

## What changed and why

### `pond_event.py`
1. `PondEventControl.validated()`: the blanket `limiter != "off"` refusal is replaced by a Windowed-only refusal.
   Limiter `"donor"` with `bed_storage="dense"` is admitted; donor with `bed_storage="windowed"` raises
   `PondEventError` ("admitted for the Dense bed only … not qualified … refused"). It runs inside `validated()`, i.e.
   before the event binds a vertical, reads a reader or sees a bed. An unknown limiter is still refused by
   `HydraulicControl.validated()` (`ExperimentalHydrologyError`, as before); an unknown `bed_storage` keeps its own message.
2. `PondEvent.__init__`: `floating_vertical.bind_shape(shape)` → `bind_shape(shape, self.control.hydraulic)`.
3. `PondEvent.step`: when `ctl.hydraulic.limiter == "donor"`, the step metrics gain `limited_cells` (int) and
   `limited_volume_m3` (float) from `accepted.step`. On CUDA these fields are views of the lateral packet the router
   already downloaded, so there is no new device read. With limiter off the metrics dict is unchanged key for key.
   The two keys are not read by the quiet monitor or any completion gate.
4. Module docstring line for step 1 updated (off by default; opt-in donor, Dense only).

### `pond_hydraulics.py`
1. `build_pond_hydraulics`: the `limiter != "off"` refusal is removed. `control.validated()` just above still refuses
   any value other than `"off"`/`"donor"` and is re-raised as `PondHydraulicsError`.
2. Module docstring and the `build_pond_hydraulics` docstring no longer say the donor limiter is refused.

### `floating_pond.py`
1. `_read_and_admit(need, what, host_need=None)`: optional host-pool bound, forwarded to the existing composed helper
   `floating_pond_cuda.admit(..., host_bytes=host_need)`. `None` is the historical call. A CPU vertical refuses a
   non-`None` host bound (it has one pool).
2. `bind_shape(shape, hydraulic=None)`: rewritten, see "Memory semantics".
3. Two class-level defaults: `_donor_bound = False`, `surface_host_bytes = 0`. They are class attributes so the three
   `object.__new__` constructor paths need no change and an off-only vertical gains no instance field.

No kernel, router, estimator, serializer, identity, storage guard or checkpoint validator was touched. No Method 5,
implicit-pressure or damping code from the reference was brought over.

## Callers inspected

- `bind_shape`: one caller in `src`, `PondEvent.__init__` (`pond_event.py`). Updated.
- `_read_and_admit`: constructor paths, `_admit_step`, `after_exchange` (all in `floating_pond.py`) and
  `floating_event_lifecycle.py:557`. All pass two positional arguments and are unaffected by the new optional third.
- `floating_pond_cuda.admit` already accepts `host_bytes`; `floating_soil_layers_cuda.admit` gates the device, then
  checks the device pool, then the host pool, and allocates/mutates nothing. No change needed in either.
- CUDA initialisation (`_set_models`, `init_cuda`, `init_cuda_held`, `init_cuda_boundary`): all set
  `surface_step_bytes = 0`, `reserve_bytes = 0` and `host_op_bytes` before any bind, which is what the new
  `bind_shape` reads. No change needed.
- Hydraulics construction: `PondEvent._runtime` passes `ctl.hydraulic` to `vertical.build_hydraulics` or
  `build_pond_hydraulics`; `rebind_pond` and `_FloatingSolver.rebuilt` reuse the stored control. Donor therefore reaches
  the existing Cpu/Numba/Cuda routers on the first build and on every topology refresh with no further edit.
- `floating_event_lifecycle.py:554` reads `vert.step_bytes` / `vert.host_op_bytes`; both keep their meaning.

## Default preservation

- `HydraulicControl().limiter` and `PondEventControl().hydraulic.limiter` remain `"off"`; no default was edited.
- Limiter off: `repr(control)` and so `config_sha256` are unchanged; the metrics dict is unchanged; `bind_shape` admits
  the same number (`retained + 3·payload + stage_step + NumPy/off step_allocation + reserve`) with the same message
  and publishes the same `surface_step_bytes` / `step_bytes`.
- The historical early return is kept exactly: a grid that is already set (including one set by `build_hydraulics`
  without a prior bind) re-reads nothing for limiter off.
- Selecting donor changes `repr(control)`, hence `config_sha256`. That is the intended identity of the new named
  experiment, not a relaxation of any check.

## Memory semantics (`bind_shape`)

- **Off, first bind**: historical bound, as above.
- **Donor**: surface bytes = max(historical NumPy/off bound, `estimate_surface_memory("local_inertial", shape,
  backend=<actual backend>, limiter="donor").step_allocation_bytes`, any already published `surface_step_bytes`).
  The off bound is therefore a floor. In the current estimator the limiter does not change the byte count and the
  Numba/CUDA step bounds are smaller than NumPy's, so the admitted device/CPU number equals the off number today.
- **CUDA + donor host pool**: `host_op_bytes + SURFACE_PACKET_BYTES + STEP_OBJECT_BYTES`, the constants imported from
  `surface_routing` (the estimator's own per-step host side), passed as the separate host bound.
  `floating_soil_layers_cuda.admit` adds its allowance and host reserve once.
- **Donor after off, same shape**: no early return; the donor requirement is read and admitted. A repeated donor bind
  re-reads nothing.
- **Off after donor**: early return; the reservation is not shrunk.
- **Atomicity**: `surface_step_bytes`, `step_bytes`, `surface_host_bytes`, `_donor_bound` and `shape` are assigned only
  after `_read_and_admit` returns. A refusal on either pool leaves the vertical as it was and the same call can be retried.
- A non-`HydraulicControl` argument or an unknown limiter is a `FloatingPondError` before any read.

## Tests added (not run)

`tests/masy_donor_compat/test_admission.py`, reusing the genuine actual-MAPLE builders in
`tests/pond_event/pond_helpers.py` (added to `sys.path` by the test file):

- defaults are limiter off; Dense donor control validates; Windowed donor refused; Windowed off untouched.
- Windowed donor `PondEvent` refused before the vertical is bound or its reader called.
- `PondEvent` hands its actual control to `bind_shape` (a donor event on an off-bound vertical triggers a re-read).
- `build_pond_hydraulics` accepts donor, refuses an unknown limiter.
- Dense numpy event: donor keys present only for donor; audits close.
- Genuine cap + continuation on the 3×4 plane (thin film, lagged friction, 2 s step): off rejects, donor accepts
  with `limited_cells >= 1`, then one continuation step. No completion is asserted.
- `bind_shape`: historical off number, refused-then-retried first bind, donor-after-off, no shrink, floor against an
  earlier reservation, foreign control refusal, CUDA host bound and atomicity.

Two things to know about these tests:
- The `bind_shape` tests use a metadata-only `FloatingPondVertical` (`object.__new__` plus the byte attributes
  `bind_shape` reads). There is no floating-vertical fixture in this tree, and I did not build a full native owner
  blind. No such object is ever stepped.
- The CUDA bind test monkeypatches `floating_pond_cuda.admit` with a recorder to check the composed device/host
  requirement without a device. It does not exercise the real two-pool reader.

## Proposed checks for Codex

1. `pytest tests/masy_donor_compat/test_admission.py`
2. `pytest tests/pond_event` — expect the failure described under concern 1, and nothing else.
3. Off regression: `config_sha256` and a short evolve of a default Dense event before/after this change, bit for bit.
4. Real CUDA: a `FloatingPondVertical` bound off then donor with a host budget just below and just at
   `host_op_bytes + 16512 + allowance + host reserve`; confirm refusal, unchanged fields, then successful retry.
5. The named restart: load the saved end of wind2, construct with
   `HydraulicControl(limiter="donor", friction_treatment="implicit_quadratic")`, confirm the accepted-boundary
   validators accept or refuse on their own terms (see concern 3), then run water2 and inspect
   `record.metrics["limited_cells"]` / `["limited_volume_m3"]` and the water/sediment audits.

## Unresolved concerns

1. **Existing test now stale (outside my writable scope).** `tests/pond_event/test_pond_event_state.py:81-82` expects
   `PondEventError` matching "donor limiter" for a Dense donor control. Dense donor is now admitted, so that assertion
   will fail. It needs deleting or pointing at Windowed; I did not edit it.
2. **The cap test is designed by arithmetic, not observation.** Off should reject because an upstream cell would lose
   about 7.8e-5 m³ of its 2.5e-5 m³ at CFL ≈ 0.18. If the router has a dry-face threshold above 1e-4 m, or the
   sediment stage objects to this thin-film state, the test fails for reasons unrelated to the backport.
3. **Restart identity (checked by grep only, not a full trace).** The accepted-boundary modules
   (`floating_boundary_checkpoint_cuda`, `floating_boundary_recovery_cuda`, `floating_wind_handoff_cuda`) compare the
   soil config sha (`owner.config.sha256` / `root.config.sha256`) and source witness; I found no comparison against
   the `PondEvent` digest there, so a donor event should be able to open on the saved end of wind2. The MID-event
   resume paths (`floating_resume`, `floating_resume_cuda`, `floating_checkpoint`, `floating_continued_checkpoint`) do
   bind `event.config_sha256`, so a checkpoint written inside a limiter-off water event will be refused by a donor
   event. I left all of these strict as instructed. Check 5 will show whether the boundary route really is free of it.
4. **Per-step host admission on CUDA.** As in the reviewed reference, the donor host allowance is admitted at bind
   only; `_admit_step` still admits `host_op_bytes` per step. It is published as `surface_host_bytes` should a per-step
   host bound be wanted.
5. **Metrics consumers.** I found no consumer in `src` that requires an exact key set of `record.metrics`; I did not
   search outside this directory.
6. **Docstring left as is.** The `floating_pond.py` module docstring still says CUDA/Windowed are refused for the
   vertical. That is stale but unrelated to donor, so I did not touch it.
