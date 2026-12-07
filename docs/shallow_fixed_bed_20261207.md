# Shallow fixed-bed wind–water–wind qualification

The separate `masy.paired_shallow_wtw_runner:main` profile connects native
partial-depth soil storage to the explicitly selected SYRUP
`bottom_drainage="open_through_base"` option. It accepts the three actual events
wind_1, water_1 (rain and genuine recession), wind_2, including final native wind
settlement, handoff and any required capacity-return recession.

The experimental lower boundary reuses native gravity drainage above field
capacity wherever sediment cover is positive. Fully exposed base retains zero
infiltration. Native capacities use actual material thickness; no nominal soil
is invented below the base. Storm drainage and event-boundary/wind-handoff
bottom export are separately reported, with their sum exposed as
`water.cumulative.total_bottom_water_export_m3`.

The selected fixed diffusion coefficients retain the nominal equal-layer
mapping used by the comparison cases. Equivalence to donor-depth diffusion on
partial layers is not claimed. The user also retains the documented dry-wind
approximation over real water inventories and the existing exterior-outlet
approximation. Historical profiles keep their meanings, full-depth guards,
source pins and old checkpoints.

Accepted source pair:

- MAPLE `cac231e92ce963ee749a413be50ae8fd5d0c1e2c`.
- SYRUP `bc5db454956b87406f8f2c0a12869ea3049363e5`, published on
  `integration/masy-shallow-basal-20261207`.
- MASY `a7fd0addb2c00d674e2b7d67009c4f63c787ae84`, published on
  `integration/masy-thin-bed-wtw-20261207`.
- Unused LEAF source `c4a096169136a567f0450d3cce5ba82decea8c61` is recorded by
  the immutable runtime; this is a bare case without ET or growth.

The native SYRUP package digest is
`8da2e9ad5d853fb2b25f578ac12d0f605f3c15d4ea7d0993c66d48f33b2dccbe`.
The exact four-source CUDA lock is
`ca4aa78754d5476196f3c83739c5eef415c761dc1ae9794b56be71f8dcfec214`.

Bounded checks include 28 new native CPU/Numba/refresh/codec controls, 12 actual
CUDA component combinations, exact legacy output/parameter parity and 78
wrapper/control tests. The genuine public cold-worker short shallow sequence
completed all three events; a fresh restart after water1 executed only wind2.
All 49 saved physical arrays, native bed/root/routing/configuration metadata,
clocks and accounting matched exactly. Both basal-loss terms were positive and
native water/class budgets closed without water reset.

The full requested domain also passed a native clock-zero checkpoint preflight
and a genuine cold restore: all 49 arrays matched, initial bed holdings and
fixed/world elevations matched the authenticated native genesis, absent lower
soil layers held no water and matrix history remained fresh. These checks
establish the declared Dense CUDA computational path, not field validation,
windowed support or compatibility with arbitrary future source revisions.

Core source received independent Claude review and Root verification. Task-only
control corrections identified by Claude were independently verified with
synthetic control tests and a read-only peer source audit after Claude's actual
usage limit. Production uses the unchanged per-event supervisor through its
previously accepted three-event adapter, with 40 hours per event. The observer
only reports evidence; a queued notification is not proof of delivery or
physical completion.

Exact local inputs, terrain, forcing, arrays, model diagnostics and run receipts
remain local under `agent_handoffs/tasks/shallow_basal_drainage_20261207` and the
parent thin-bed preparation task. The source-only qualification and review
records distinguish source acceptance, computational checks, launch and eventual
physical completion. No existing GPU1 source lock or scenario was changed.
