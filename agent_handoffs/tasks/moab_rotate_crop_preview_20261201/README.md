# Rotated and cropped Moab terrain preview

The user requested stopping the current pair, a fivefold future launcher allowance, and smaller terrain previews before restarting. New simulations remain stopped pending the user's visual review.

The CPU helper aligns the active footprint's principal long axis with raster Y, resamples the existing avalanche-relaxed elevation once at 25 cm, and retains the upper 259 of 388 rows. The cropped raster is a bit-identical slice of the rotated raster, with three empty outer right columns trimmed.

Both GeoTIFFs retain WGS 84 / UTM zone 12N and actual geographic locations through a rotated `ModelTransformationTag`. Raster Y is 21.91913 degrees east of the original UTM grid north. The N arrows refer to that source grid north; no geodetic meridian-convergence correction was calculated. A GIS that renders north-up can display the original geographic orientation; the raster array axes carry the computational rotation.

| Raster | Rows | Columns | Active cells |
|---|---:|---:|---:|
| Avalanche-relaxed source | 357 | 267 | 65,982 |
| Rotated full domain | 388 | 205 | 65,983 |
| Upper two-thirds | 259 | 202 | 46,646 |

The cropped bounding grid is 45.1% smaller and has 29.3% fewer active cells than the source. Two-thirds refers to the aligned Y extent, rather than an exact area fraction. The full rotated raster's extra valid cell is a normal nearest-mask rasterization effect; this is not a conservation or restart claim.

Published beside `dem_025m_filled_avalanche_relaxed.tif`:

- `dem_025m_filled_avalanche_relaxed_rotated.tif`
- `dem_025m_filled_avalanche_relaxed_rotated_top2of3.tif`
- `dem_025m_filled_avalanche_relaxed_rotated_top2of3_preview.png`
- `dem_025m_filled_avalanche_relaxed_rotation.json`

No GPU, model or avalanche simulation was started for this preview. Resampling a relaxed raster does not qualify a new complete native bed or a coupled restart. After user review, build and validate a genuine native initialization for the new geometry and identical starting clones, wind buffering/regional support, and fixed water outlets for both experiments. Preserve intended wind directions under the new model axes: `local direction = source-grid direction - 21.919129966747576 degrees`, modulo 360. No forcing file was changed or run here.

The reviewed future controller `owned_gpu_40h.py` allows 144,000 wall seconds and CPU soft/hard limits of 144,000/144,010 seconds: five times the stopped run's eight-hour budget. Other resource and cleanup safeguards remain unchanged. The controller is not scheduled; PNG review is required before a new simulation.

Source-only Claude reviews and independent numerical/visual checks are archived here. Actual rasters, PNGs, model arrays and raw model logs remain local and are excluded from Git publication.
