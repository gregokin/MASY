The bare-terrain paired runner accepts `--hydraulic-limiter donor` through a
separately pinned compatibility profile. Its omitted option remains `off` for
historical reproducibility. The new profile is for the existing Dense CUDA,
irregular-footprint source pair and the original supplied Jornada soil law.
It does not adopt the newer upstream implicit-pressure or Method 5 solvers,
momentum damping, a new global default, or a different MAPLE runtime.

SYRUP's existing surface router limits the combined outgoing water across all
faces of a donor cell to its available post-vertical-stage water. The same
limited face flux drives continuity, momentum, export and sediment transport.
The compatibility branch admits this native option through PondEvent and its
floating layered vertical, accounts for its host/device memory requirements,
and reports limited cells and withheld volume. Its physical kernels, timestep
bounds, conservation tolerances and completion rules remain unchanged.

The limiter choice is bound into the new checkpoint identity. An old `off`
checkpoint cannot silently load as `donor`. For the December 3 water2 retry,
the explicit original wind2 recovery path creates a new source-bound epoch
from the saved physical boundary, without running wind1, water1 or wind2.
Qualification must compare every recovered physical array and the full new
native checkpoint against the retained old boundary, then reopen the new
checkpoint in a fresh process before transport. Missing historical prefix
accounting remains labelled as missing; the retry counts water2 once.

The stopped active-water inspection is retained as diagnostic evidence and is
not an executable restart. Rainfall for this retry starts again at water2's
beginning: 600 seconds at 360 mm/hour, followed by genuine native recession.
The user-approved fixed exterior elevations and close-uphill-faces rule remain
in force. Original outputs and checkpoints are retained. This produces a
sequence with water1 using the historical `off` setting and retried water2
using `donor`; comparisons must record that numerical-method distinction.

The per-event launcher allowance remains 40 hours for water2 itself. A failed
trial, a timestep floor, a resource limit or a wall limit still means an
incomplete event. The source-only review, exact runtime lock, physical recovery
comparisons, CPU/GPU controls and real launch identity are recorded under
`agent_handoffs/tasks/water2_donor_restart_20261203/`. Tests of the compatibility
profile do not establish a completed full storm or new scientific validation.
