# Matched 5 cm null control

This task runs a fresh null–water–null–water control for the completed shallow
wind–water–wind–water experiment. Both use the original native 5 cm sediment
genesis over the same fixed bed on the relaxed, rotated, reduced Stream 3
footprint: 202 × 259 cells, 46,646 active cells, 0.25 m spacing, 2,915.375 m².
The original full-holder digest and soil configuration match exactly.

| Event | Forcing | Completion |
| --- | --- | --- |
| Null1 | 2 hours, zero shear velocity, 12 ten-minute blocks | Native wind finalization and water handoff |
| Water1 | 600 s at 1,080 mm/hour, then native recession | 100 µm maximum excess depth |
| Null2 | 2 hours, zero shear velocity, 12 ten-minute blocks | Native wind finalization and water handoff |
| Water2 | 600 s at 1,080 mm/hour, then native recession | 200 µm maximum excess depth |

Both storms retain the area-scaled mean excess limit of 0.333333333 µm
(0.0009717916666666667 m³ on this footprint). Every other native completion
field is unchanged. Native water reconciliation belonging to either null
period retains the 100 µm limit used during wind2 in the comparison.

MAPLE still performs actual avalanching and creep. The zero forcing suppresses
saltation; these processes are not disabled by the coordinator. Periodic
sediment boundaries, closed surface links, regional open support, fixed soil
diffusion, open basal drainage, zero exposed-bed infiltration, native donor
limiting and net-erosion water removal are preserved. There are no plants, ET
or growth. Water and sediment inventories remain with their native owners.
The closed native four-row schema calls its scenario kind `wind`; the explicit
comparison kind is `null_water_null_water`, and both wind files contain only
zero shear. No real-wind prefix is reused.

The user selected the completed experiment's historical immutable versions:
MAPLE `cac231e92ce963ee749a413be50ae8fd5d0c1e2c`, SYRUP
`534060c4649454c85e056267bac0c3c3ee49c4ca`, and the MASY four-event wrapper
`6cea59842c0499238d23297620125a51ab0a79cc`. Current upstream work is excluded
explicitly. The comparison experiment originally imported wind1 from SYRUP
`800b1af` / MASY `d919ec3`; its water events used the selected SYRUP version.
Keep that source qualification in the eventual export comparison. The completed
wind case's native water sediment export was 6.667312609424658 kg. Its separately
accounted wind-related water loss is not sediment export.

The additional controls call the unchanged locked transport runner. The full
per-event completion map and plan identity are sealed into every restart.
The static native checkpoint carrier keeps its water1 recipe; water2 selects
its own policy only while the actual water occurrence is constructed and run.
The accepted execution allowance is 72,000 one-second calls and 200 active wall
hours **per event**, with a 16 GiB segmented water journal and bounded movies.

Claude reviewed source only. The original `verify_check.py` is retained because
the immutable runtime plan names its bytes; it is not accepted as the
qualification verifier. Use the additive `verify_check_v2.py`. It authenticates
the actual after-water1 restart selection, cursor and clock and distinguishes
policy evidence from CPU/native tests and reviewed source from the GPU result's
sealed policy map. It never invents per-occurrence policy fields.

Actual terrain, forcing, native checkpoints, runtime locks, review receipts,
guard configuration and run results stay in local artifacts beside this source.
The owner retains a genuine Popen relationship with the guard, and the guard
owns/reaps the model. A separately pinned read-only watch queues same-thread
failure/completion evidence. A held model is incomplete. Notifications never
authorize a restart or another model. Verify native completion, budgets and
original-parent waits before producing the export comparison and movies.
