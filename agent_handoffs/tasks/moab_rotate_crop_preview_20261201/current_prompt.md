Prepare the requested smaller terrain for user review, without restarting simulations.

Baseline: MASY5587129f52e3c88d2e4148128670b49cbe9739ae; source elevation dem_025m_filled_avalanche_relaxed.tif SHA866b51d8bb5a9ac8d0c530f797645306018a35565063fba094985e12eac4c6c9. Preserve original files, all stopped-run archives, unrelated changes and other jobs.

The user explicitly ordered the current run stopped, five times its previous8h wall/CPU launcher safeguard at future restart (40h), full-domain rotation to align long axis with raster Y, then upper two-thirds along that Y extent. Write full rotated TIFF, independently cropped TIFF and informative PNG beside the source. No new model/GPU simulation before user visually checks the PNG.

Writable scope: this task directory and only the new requested output names in the source directory. No upstream runtime/physics changes. Root writes the generic helper; Claude independently reviews source only. No saved terrain/forcing/model arrays or payload logs may be sent. Exact submitted file hashes, CLI/session/PID/start identity, normal permissions, raw separate stdout/stderr, bounded deadlines and reaping are archived per role.

Acceptance: real CPU preprocessing with unchanged25cm resolution, truthful projected-CRS rotated affine and PixelIsArea mask; no NoData contamination; same geographic locations; pure crop slice; source unchanged; original/full/crop PNG common scale and crop indication; original model/controller/queue stopped and reaped; future launcher40h allowance source independently reviewed; independent coordinate/mask/analytic-plane/interpolation/crop checks; save verified artifacts without overwrites. This is a preview, not a native-bed/restart or new-model acceptance.
