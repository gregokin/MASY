# Native wind erosion water-loss audit

Baseline: owning SYRUP `8e6fc88a5d9bb988d4dd010001cabea590c2cc70`, read clean in the new task worktree. This is source/design evidence, not a model/GPU execution or scientific validation.

The approved option removes the water in a cell's **net eroded top strip at a completed wind-event boundary**, using accepted prewind layer moisture. Wind deposition introduces no new water. The existing default preserves water and remains an unchanged execution branch. Surface water is carried unchanged by wind transport; this option does not remove ponded water, perform ET or transport water with saltating sediment. The latter option is deferred.

## Verified interfaces and critical distinctions

`floating_wind_handoff_cuda.stage_wind_handoff` currently compares the complete parent and finalized child beds, reads only native dirty columns and obtains both the hydraulic reconcile set (`changed`) and the raw actual-depth-change set (`dc`). It then calls the owner-free `native_floating_soil_cuda.reconcile_selected_columns`, constructs a continued state, verifies whole inventory and accumulates the native lifecycle ledger. Adoption verifies staged content integrity before moving the head, consumes the candidate once and retains an accepted-boundary weak reference.

The CPU handoff follows the same overall structure but is a separately qualified NumPy path. The first implementation can explicitly refuse a nondefault policy there while supplying a pure CPU arithmetic oracle. It must not advertise a GPU law as qualified CPU handoff support.

Native hydraulic equivalence is not erosion equivalence: if both old and new actual depths exceed the nominal profile bottom, porous slab widths and the bottom flag may be unchanged. Those cells still lose water under the approved rule. Select erosion from the raw canonical depths, not from hydraulic `changed`, a routing threshold, gross saltation pickup or rounded world elevations.

The existing floating frame is surface-following and retains layer-index inventories before its native capacity/gravity reconciliation. The proposed operation debits each prewind row, then keeps those reduced rows in that existing frame. It does **not** shift surviving rows upward through S1 overlap remapping or import water from unmodeled deep soil. S1 advection would change moisture distribution and subsequent native gravity exports and has not been approved here.

Consequently an event can contain both the new named erosion-water loss and the existing independent capacity return/basal drainage. The latter remains governed by the selected native lower-boundary law. A capacity return to the surface is internal and can require real recession; it is not a second external erosion-water loss.

## Approved arithmetic

Use authoritative native canonical mass-derived depths `D0` and `D1`, the configured nominal edges `e[k]`, and accepted prewind stored layer water `W0[k,c]` in meters. The fixed-base/domain descriptor must remain compatible.

```
r[c] = max(D0[c] - D1[c], 0)
h[k,c] = max(min(D0[c], e[k+1]) - e[k], 0)
a[k,c] = max(min(r[c], D0[c], e[k+1]) - e[k], 0)
fraction = a / h                           # only where h > 0
requested_loss = W0 * fraction
Wloss = W0 - requested_loss
actual_loss = W0 - Wloss
```

The ratio-first calculation avoids forming a large inverse thickness. Full removal uses exact zero for the surviving row. A zero strip and every inactive/unselected cell retain the original water bits. There is no arbitrary floor, epsilon, clipping of sediment depth, residual-water protection or compensation between layers. In particular `floating_transpiration.floating_withdraw` is unsuitable: that plant law protects `theta_residual*h`, whereas erosion removes water contained in all eroded material.

Only represented prewind layers carry water. If erosion reaches beyond the nominal profile, all represented rows may be removed, but no unmodeled deep water is invented. Complete exposure removes all tracked soil water before native geometry reconciliation, preventing that same inventory from being returned or exported a second time. Deposition-only and gross erosion/deposition with zero net depth change introduce no erosion-water debit.

## Staging, budgets and adoption

1. Admit the new bounded state/scratch memory before allocating or mutating anything. Preserve the accepted parent, finalized child bed and original soil state.
2. Make a genuine continued intermediate soil state on the **old column geometry** after the debit. Check its independent closure against the accepted prewind state, with the sum of actual per-row debits as its loss term. Do not define loss merely as a difference of global storage sums.
3. Feed that intermediate state into the existing native selected-column reconciliation only for its original hydraulic `changed` set. Raw erosion-only columns do not force a gravity cascade when native geometry/properties did not change.
4. Check the existing reconciliation closure against the intermediate state, not the original prewind state. Then check the full lifecycle balance with the new loss subtracted once.
5. Bind the selected policy, loss receipt, new state and ledger into the existing candidate integrity/epoch. Publish only through genuine adoption. A stage refusal or callback refusal leaves the accepted parent untouched and the unadopted candidate retryable; repeating adoption cannot debit a second time.

Report `wind_erosion_loss_m3` as a separate optional lifetime ledger term. Do not label it ET, bottom export, runoff, a reset or sediment export. Surface return remains internal. The new loss receipt needs its own schema and before/after storage, actual loss, residual, native MAPLE-derived bound and erosion-column count. Its rounding budget must reflect the actual arithmetic/reduction term count and real operands. The existing preservation branch's ledger keys, receipt vocabulary and arithmetic stay unchanged.

The shared lifecycle has four balance-formula sites to audit: CPU occurrence close, CUDA occurrence close, daily hand-back and `_balance_check` used by checkpoint restore. All must subtract the optional term and carry its scale into the native bound. `_scalar_ledger` must admit and validate the new optional nonnegative finite scalar. Native event-local hydraulic ledgers remain unchanged: the lifetime handoff ledger owns this boundary-only loss.

## Policy identity and persistence

Use `soil_water_policy='preserve'|'remove_net_erosion'` at CUDA start and stage. Bind it immutably to the genuine wind context and reject a stage/context mismatch. Missing policy means the old preservation default.

Keep the old context record byte-identical. The opt-in uses a separate versioned context schema with an explicit policy field; the new codec accepts that closed branch and verifies it against the cumulative optional ledger and restored context. Old codecs/locks are not rewritten or weakened. The accepted boundary already stores native water, lifetime ledger, context and source identity; combined MASY restart additionally binds input/schedule policy, accepted event cursor and native receipts. Immediate `_LAST` is process-local and cannot replace the persisted scheduler cursor across restart.

## Proposed owning files and verification

- New `floating_wind_water_loss` helper: CPU oracle and resident CUDA implementation of only the approved top-strip debit, with an independently closing receipt and declared memory/traffic.
- `floating_wind_handoff_cuda`: explicit context policy, opt-in stage, intermediate-state closure, separate ledger/receipt and existing adopt transaction.
- `floating_wind_handoff`: explicit rejection of unsupported nondefault CPU policy; preserve path unchanged.
- `floating_event_lifecycle` and `_cuda`: optional ledger and all lifetime balances.
- `floating_boundary_checkpoint_cuda`: new closed opt-in context branch, policy/ledger consistency and native restore verification.

Tests must include analytic multi-layer and partial-cover examples; residual-bound water; all exposed/deposition/zero-net cases; both depths above `H`; raw depth change without hydraulic reconciliation; inactive bit preservation; original parent nonmutation; stage/adopt retry and duplicate refusal; context-policy mismatch; save/load policy/ledger/state identity; restart without replay; new loss plus native surface/basal terms; exact old default outputs/receipts/ledger keys; and actual CUDA agreement with CPU arithmetic. Short dense/coupled GPU qualification is independent of source and CPU tests. No model or GPU action is implied by this audit.
