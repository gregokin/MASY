# Serial null–water–null–water run

The user requested the next scenario on
`integration/masy-current-upstreams-20261203` after the running donor-enabled
water2 recovery completes. A persistent serial controller was armed on
2026-12-04 at 16:25:36 UTC; its actual process identity and waiting state were
independently verified. No successor transport had started at that verification.

The selected source set is MAPLE `cac231e92ce963ee749a413be50ae8fd5d0c1e2c`,
SYRUP `14e3c3e366a56395eaf59cd1336bad3ee77230e5`, and MASY
`52f15a490028742f2880f58e4137dc14339e5db3`. These include the accepted pool and
current MAPLE compatibility changes described in
[the integration qualification](current_upstream_integration_20261203.md).
LEAF remains locked at `c4a096169136a567f0450d3cce5ba82decea8c61`; this is a
bare case and executes no plants, ET or daily growth.

Both scenarios start from the same complete native clock-zero bed, based on the
avalanche-relaxed Moab DEM rotated and cropped to its upper two-thirds. This
retains the 259 × 202 grid, 46,646 active cells, 0.25 m spacing and 200 µm soil.
The current-source native host loader reproduced the original full holder
digest exactly. Every terrain, soil and forcing input file is byte-identical to
the original null scenario; its new v2 manifest explicitly declares the current
qualified hydraulic controls.

The four events are:

1. Null wind: two hours at zero shear in twelve 10-minute blocks, alternating
   the original SE/SW directions transformed into the rotated coordinates.
2. Rain: 600 seconds at 360 mm/h, followed by genuine native water recession.
3. The same null wind sequence, retaining native creep and avalanching.
4. The same rain and native completion requirement.

Wind retains periodic sediment transport, closed creep/avalanche links and
regional `open_support`. Water retains fixed local downhill exterior
continuation and closes faces that become uphill at event boundaries, without
reopening them. This remains the user's documented test approximation.
Water uses local-inertial hydraulics, donor limiting, implicit-quadratic
friction, momentum weight 1 and CFL 0.5. Experimental implicit-pressure and
Method5 solvers are outside this run.

The controller observes the existing water2 job without changing it. Dispatch
requires its successful original guard receipt, native four-event completion,
exact old source/input identities, closed accounting epoch, model reaping and
both original process births gone. The recovery legitimately lacks complete
prefix accounting; this does not prevent acceptance of its closing water2 epoch.

After that gate, the controller checks that physical GPU1 is idle, runs a
checkpoint-only full-domain native GPU preflight, and requires successful exit
and independent validation of clock zero, no transport, initial holders, soil,
domain and forcing. Only then may it start the four-event scenario from the
new source-bound initial checkpoint. The unchanged supervisor allows **40 hours
per event**, with the original resource limits. There is no 40-hour limit on
the whole scenario. Other devices and jobs remain untouched.

The controller checks terminal native/guard completion and queues follow-ups to
the existing conversation for launch, failure/hold and final movies/export
comparison. A queue receipt alone is not evidence of notification delivery.
The existing water2 failure watcher remains active. The latest user request
supersedes its older instruction against starting a successor; this controller
is the sole successor dispatcher.

Root independently reviewed Claude's controller and ran 31 control tests. Seven
launcher-gate tests also pass. Claude's independent follow-up accepted the Root
helpers after the four-source freeze comparison was corrected. Full-domain
GPU capacity and physical completion remain pending until their actual checks.

All local controls, hashes, raw source-only review receipts, native provenance,
and live process receipts are under
`agent_handoffs/tasks/null_after_water2_20261204/`. The controller is
PID 2506984, start ticks `126082755`; read its actual state before treating it as
live. The new runtime lock SHA256 is
`971f0568632d21549cd04da82700bf151ea1f85503f395ad47ecbdcda31d61e8`.

For the eventual export comparison, authenticate and sum original scenario A
water1 and recovered water2 exactly once. Assemble its movie history only
through the accepted original wind2 boundary, then append the successful
recovered water2 history; exclude the earlier failed water2 continuations.
Record the requested source-version difference: A water1 had donor limiting
disabled, A water2 uses the donor backport, and B uses the new
integration branch with donor limiting for both water events. The resulting
comparison includes that version/control difference as well as the wind effect.
No automatic scenario A rerun is authorized by this plan.
