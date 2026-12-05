# Source and control differences

The null scenario used the requested newer integration branch. The wind scenario retains its original accepted prefix and separately qualified donor-limited water2 restart; it was not rerun.

| Source epoch | MAPLE | SYRUP | MASY |
|---|---|---|---|
| Wind case: original through wind2 | `c4b9343706240d3f98e9abb9c7274958a45438cc` | `d1fdd218010c81dd4cecf1c830c6f31adff6bd8c` | `846c301ad7af178ee0fd9461ce7535b59d790d2e` |
| Wind case: recovered water2 only | `c4b9343706240d3f98e9abb9c7274958a45438cc` | `b1df925c018497223e93918c3e1977f3dd1cdd51` | `5e45a1fe7cf70bae3c05126c55618ce30f164979` |
| Null case: all four events | `cac231e92ce963ee749a413be50ae8fd5d0c1e2c` | `14e3c3e366a56395eaf59cd1336bad3ee77230e5` | `52f15a490028742f2880f58e4137dc14339e5db3` |

LEAF is unchanged and unused; these are bare-landscape cases.

The original wind-case first storm did not use donor limiting. The recovered wind-case second storm and both null-case storms used native donor limiting, implicit-quadratic friction and CFL maximum 0.5. No new solver choice was made for postprocessing.

Both scenarios have the same initial full physical-holder digest, initial elevation/mask, soil configuration and fixed exterior continuation boundary assumption. Local uphill faces are closed at event boundaries under the user-approved approximation.

Source-version and first-storm donor differences limit attributing the export difference to wind alone. The first wind-case export is an inventory-based estimate because its original direct native outlet tally/audit was not retained. Failed water2 attempts are excluded, and the successful recovered water2 tally is added exactly once.
