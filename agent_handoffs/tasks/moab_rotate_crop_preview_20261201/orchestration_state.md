# Preview ready; user review required before a new simulation

The user explicitly stopped the old run at 2026-12-01 02:35 UTC. Its controller terminated and reaped worker 1749674. The serial coordinator stopped, and the null scenario was never launched. Old partial output, logs and genesis are preserved.

New full-rotation and cropped TIFFs, the PNG and provenance JSON are saved beside the avalanche-relaxed TIFF; see publication_receipt.json. Source: 357 rows × 267 columns, 65,982 active cells. Rotated: 388 × 205, 65,983 active. Cropped: 259 × 202, 46,646 active. Resolution stays 25 cm. Raster Y is 21.919129966747576 degrees clockwise from source UTM grid north. Retain the upper 259 of 388 rows and trim three empty right columns. The bounding rectangle is 45.1% smaller; the crop retains about 70.7% of the original active area.

The original projected CRS and actual geographic locations are retained through the rotated affine. Elevation was bilinearly resampled once within a nearest-cell footprint mask. No new native avalanche or model was run. Source-only Claude reviews and independent coordinate, mask, analytic-plane, interpolation, crop and visual checks passed. Original data remain unchanged.

Future launcher source owned_gpu_40h.py defaults to and permits a maximum of 144,000 wall seconds, with CPU soft/hard limits 144,000/144,010. Other guards are unchanged. The old eight-hour controller is archived and stopped. Nothing is queued to resume. The future_launch_policy.json explicitly requires user PNG review.

After user review, a genuine new-geometry case/genesis, identical clones, wind support, coordinate-direction mapping and water outlets require preparation and qualification. The old full-domain native genesis must not be adopted as if the geometry were unchanged.

Final helper SHA: e7779a9106dfccdaf2b0de5c8b1d06a787691f063033ac3015b02f4f8fc0f99a. All three exact source-only Claude reviews completed and were reaped. Final source-grid-north labels accepted and the publication hashes updated. No new simulations started.
