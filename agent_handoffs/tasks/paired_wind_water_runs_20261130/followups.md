# SYRUP developer follow-up

User-approved temporary boundary approximation: fixed local downhill continuation
at full-footprint edges; before each native water occurrence close currently declared
faces that have become uphill, and never reopen them automatically. Both experiments
use the same initial exterior elevations. The new interface is published on SYRUP
`integration/masy-paired-wind-water-20261130`, commit4cb9573.

General evolving outlet physics, including zero/uphill normal drop during an active
water event, stage/backwater conditions, momentum and reopening, remains a SYRUP
follow-up. The native active-event positive-drop guard remains authoritative; the
adapter does not invent a minimum slope or override it to finish an experiment.

Combined persisted restart after outlet-set changes is unqualified. This runner
retains truthful inspection diagnostics and accepted native boundaries in memory;
its JSON/NPZ movie and boundary dumps are not portable combined checkpoints.
