## terrain_review: session 59a0f917-e074-4ada-b5d4-ad814bf859ff

# Source-only review: rotation/crop preview and 40 h launcher

**No high-severity defects found. One medium defect, conditional on the footprint geometry (M1).** Everything else is low or optional. Nothing was executed; findings are from reading the three sources, and the launcher comparison is a visual line-by-line read, not a byte diff.

## Medium

**M1. The north arrow can silently disappear on the rotated panels** — `prepare_rotated_terrain.py:173-177`

- **Cause:** the arrow tip is placed in data coordinates, and matplotlib's default `annotation_clip=None` drops the whole annotation (arrow and "N") when the tip lies outside the axes.
- **Geometry:** the tail sits 0.15·W from the right edge and the arrow length is 0.11·H. After rotation the panel is tall and narrow by construction, and the north vector in the principal frame is `(-ey[0], ey[1])`.
- **Trigger:** the long axis points west of north and `|sin(azimuth)| · H/W > 1.36`. For example, H/W = 3 with azimuth beyond about −27°, or H/W = 2 beyond about −43°. The mirror case (axis east of north) needs H/W > 7.7.
- **Effect:** the PNG is written with no error and no north arrow on the full panel, and possibly the cropped one. That breaks the "truthful geographic-N arrow" requirement.
- **Fix:** pass `annotation_clip=False`, or anchor in axes-fraction coordinates and scale the length by `min(W, H)`.
- **Status:** the direction maths is correct; only the visibility is at risk. Root can settle this from the receipt's azimuth and rotated shape.

## Confirmed correct

**Rotation and georeferencing**
- **Rotation sign** (`:66-70`): `ey` is the largest-eigenvalue vector, flipped so its northing component is non-negative. `ex = (ey[1], -ey[0])` gives a right-handed frame, so there is no mirroring. Row 0 is the northern-pointing end (`:85`).
- **Pixel convention:**
  - Source origin (`:50`) is the outer corner of cell (0,0) and honours non-zero tiepoint I/J.
  - Cell centres use +0.5 consistently (`:60-61`, `:84-85`, `:88-89`).
  - The bounding box uses the correct rotated-square half-extent (`:72`).
- **ModelTransformationTag** (`:119-125`, `:129`):
  - The matrix maps (col, row) corners to `corner + col·res·ex − row·res·ey`.
  - It is written row-major as 16 doubles under tag 34264.
  - Pixel scale and tiepoint are deliberately not copied, so no north-up claim is made.
  - Geo keys and NoData are copied verbatim.
  - The trim offsets (`:115`) and crop offset (`:214`) feed the transform correctly.

**Resampling and crop**
- **Masked bilinear** (`:90-109`):
  - The mask is the nearest source cell.
  - Weights use only in-bounds valid neighbours and are renormalised.
  - The nearest cell is always one of the four neighbours with weight ≥ 0.25, so the denominator is never zero.
  - The sentinel never enters the numerator, and holes stay NoData.
  - This is a single resampling pass.
- **Crop** (`:209-216`): `keep = ceil(2·rows/3)` of the compact raster, and `full[:keep, c0:c1]` is a pure slice, so it is bit-identical. Only columns are trimmed, and the top row is non-empty by construction.

**Plot and scope**
- **Plot:** common `Normalize` from source valid min/max (`:150-151`), correct crop line (`:178`), correct azimuth in the title (`:184`), and dimensions and resolution shown.
- **Source integrity:** the source is opened read-only, the output directory must be new (`:205`), and the hash is re-checked (`:230`).
- **Scope:** there are no model or GPU imports, and the receipt flags `combined_restart=False` and `new_model_run=False`.

## Low / optional

- **L1. `source_dtype` is hardcoded** (`:220`, `:35`): any float kind is accepted, so a float32 source would be upcast and recorded as "float64". Enforce `z.dtype == np.float64` or record the real dtype.
- **L2. Single-value `GeoDoubleParamsTag` crashes** (`:136`): tifffile unpacks one-element tags to a scalar, so `len(value)` raises `TypeError`. It fails closed but leaves an empty output directory.
- **L3. No atomicity:** a failure in plotting or in `json.dumps(crs=…)` (`:228-243`) leaves TIFFs without a receipt. Serialising the tifffile geo metadata (`:34`, `:232`) relies on its values being JSON-compatible, which I believe holds but did not verify.
- **L4. 0.25 m is not asserted:** only positive square cells are checked (`:42`). An optional `sx == 0.25` guard would bind the stated requirement.
- **L5. "N" label sits at the arrow tail** (`:175`), not the tip. This is cosmetic.
- **L6. Sub-metre relief** leaves `levels` empty (`:166`); matplotlib only warns, so this is harmless.

## Launcher: `owned_gpu_40h.py` vs `previous_owned_gpu.py`

Only two lines differ:

| Line | Previous | 40 h version |
|---|---|---|
| `:17` default `--wall-s` | 14400 | 144000 |
| `:20` maximum allowed | 86400 | 144000 |

- **Limits:** 144000 s is 40 h, which is 5 × 28800. The unchanged `:39` gives CPU soft 144000 and hard 144010, as requested.
- **Safeguards:** every other line appears identical, including the lower bound of 1 and the UUID allow-list. The idle probe, interpreter allow-list, 8 GiB disk check, file-size/core/open-file limits, 6 GiB RSS, 11136 MiB device, 4 MiB log limit and process-group cleanup are also unchanged.
- **No launcher defects.**

Three points to be aware of, none of them defects:
- The previous default was 4 h (14400), so the 8 h budget must have been passed explicitly. The new default now equals the cap, so omitting `--wall-s` grants the full 40 h.
- The unchanged 4 MiB log cap and 2 GiB file cap now span a run five times longer. A run that logs at the old rate could end with `log_limit`. That is the safeguard working as required.
- `launch.json` records only the soft CPU limit (`cpu_s`, `:50`), not the 144010 hard value. This predates the change.

## terrain_correction: session 0d7935d6-f393-46f4-89f8-6f002a467767

# Correction review: no unresolved high or medium findings

**Unresolved high: none. Unresolved medium: none.** M1 is resolved, and L1, L2 and L4 are closed. Nothing was executed; both comparisons are line-by-line reads of the sources, not byte diffs, so a local `diff` of each pair should confirm the change sets below.

## `prepare_rotated_terrain.py` vs previous

The only changes I found are at `:35-36`, `:42-43`, `:136-137`, `:155`, `:176` and `:181`. `principal_frame`, `sample_rotated`, `model_transform`, the crop arithmetic in `main` and the receipt read as identical to the previous version.

- **M1 resolved** (`:176-181`):
  - **Vector:** `north` is `basis.T @ [0, 1] = (-ey[0], ey[1])`, a unit vector with a non-negative vertical component because of the sign rule at `:67`.
  - **Horizontal:** the tail is at 0.85·W and the length is 0.11·min(W, H) ≤ 0.11·W, so the tip lies between 0.74·W and 0.96·W.
  - **Vertical:** the tip lies between 0.10·H and 0.21·H.
  - **Result:** the tip stays inside the axes for any azimuth and aspect ratio, including a west-leaning narrow tall footprint and the source panel.
  - **Backstop:** `annotation_clip=False` independently prevents the silent drop.
- **L1 and L4 closed** (`:35`, `:42`): the reader now requires `z.dtype == np.dtype("float64")` and `sx == .25 == sy`, so the hardcoded `source_dtype="float64"` at `:224` and `resolution_m` are truthful. A non-native-byte-order float64 file would be rejected rather than accepted, which fails closed.
- **L2 closed** (`:136-137`): scalar numeric geotags are wrapped in a tuple before `len`. The string tags are excluded by `dtype != "s"`, and tuple values pass through unchanged.
- **Footer space** (`:155`): `rect=(0, .04, 1, .96)` is (left, bottom, width, height), so the layout keeps its top at 1.0 and the automatic suptitle placement is unaffected. The footer at y = 0.01 in 9 pt text on a 9 in figure tops out near 0.025, below the 0.04 reservation.

One low observation, not a defect: on the full panel the arrow sits between 0.10·H and 0.21·H, inside the hatched "lower third excluded" region. Annotations draw above the patch, so it stays visible, and it does not collide with the label at the lower left.

## `owned_gpu_40h.py` vs `previous_owned_gpu.py`

Only two lines differ:

| Line | Previous | 40 h version |
|---|---|---|
| `:17` default `--wall-s` | 14400 | 144000 |
| `:20` permitted maximum | 86400 | 144000 |

- **Limits:** 144000 s is 40 h, which is 5 × 8 h. The unchanged `:39` still sets CPU soft to `wall_s` and hard to `wall_s + 10`.
- **Gates preserved:** every other line reads as identical, including the UUID allow-list and idle probe, the interpreter allow-list, the 8 GiB disk check, the 6 GiB RSS and 11136 MiB device limits, the 2 GiB file and 4 MiB log limits, the exclusive-create outputs and the process-group cleanup.
- **Claims:** neither file asserts a model run, checkpoint, restart or native-case acceptance. The helper's receipt keeps `new_model_run=False` and `combined_restart=False`.


## Final north-reference review: session 92ac7d09-9b48-47e5-9d2a-8dd283ebe2c2

**Confirmed high/medium findings introduced by this diff: none.**

I compared the two files in full; they differ in exactly two places, both string-only:

- **Caption** (`prepare_rotated_terrain.py:191`): "clockwise from geographic north" is now "clockwise from source grid north".
- **Metadata** (`prepare_rotated_terrain.py:226`): `north_reference="original projected UTM grid north; no geodetic convergence correction"` is added to `common`.

Everything else is identical: source reading, PCA frame, resampling, mask, affine, TIFF writing, crop arithmetic, plot extents and arrow vectors, and the receipt's numeric fields.

The new wording matches the code. The angle is `atan2(basis[0,1], basis[1,1])`, which is the principal axis measured clockwise from the projected +Y axis, and the panel north vectors are that same +Y axis. No meridian or convergence is computed anywhere, so "source grid north" is the accurate claim.

Low-severity notes, none blocking:

1. **TIFF files will not be byte-identical.** `common` is written into each TIFF's ImageDescription and includes `helper_sha256`, so both the new key and the changed helper hash alter that tag. Pixels and geotags should be unchanged, but whole-file hashes and the receipt's `artifacts` hashes will differ. If the old TIFFs are kept, the old receipt must stay with them; otherwise replace all four outputs as one set.
2. **"UTM" is asserted, not checked.** `read_source` enforces projected, metre, PixelIsArea, but never checks that the CRS is a UTM zone. The string is correct for this source on your statement; the helper would write it for any projected-metre input.
3. **Residual wording, unchanged by the diff.** The footer still says "Geographic reference preserved in rotated GeoTIFF affine", and the receipt key is still `grid_y_azimuth_clockwise_from_north_deg`. Both read correctly as georeferencing and grid north now that `north_reference` sits in the same record, and renaming the key would be a schema change outside this scope.

This is a source-only review: nothing was run and no outputs were inspected, so unchanged pixels and geotags are inferred from the identical code and remain for root's independent check.
