"""CPU-only rotation/crop preview; never imports or launches a physical model.

The raster Y axis follows the footprint principal axis. The rotated GeoTIFF
affine retains the original projected CRS and physical locations. Elevations
are resampled once, using a nearest-cell footprint and valid-only bilinear
weights; the reduced raster is an exact slice of that resampled raster.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import tifffile


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_source(path):
    with tifffile.TiffFile(path) as tf:
        if len(tf.pages) != 1:
            raise ValueError("one raster page required")
        page = tf.pages[0]
        z = page.asarray()
        tags = {n: page.tags[n].value for n in (
            "ModelPixelScaleTag", "ModelTiepointTag", "ModelTransformationTag",
            "GeoKeyDirectoryTag", "GeoDoubleParamsTag", "GeoAsciiParamsTag",
            "GDAL_NODATA") if n in page.tags}
        meta = dict(tf.geotiff_metadata or {})
    if z.ndim != 2 or z.size > 1_000_000 or z.dtype != np.dtype("float64"):
        raise ValueError("bounded, two-dimensional float64 DEM required")
    if "ModelTransformationTag" in tags:
        raise ValueError("source must be an ordinary north-up raster")
    if not {"ModelPixelScaleTag", "ModelTiepointTag", "GDAL_NODATA", "GeoKeyDirectoryTag"} <= tags.keys():
        raise ValueError("explicit scale, tiepoint, projected CRS and NoData required")
    sx, sy, _ = map(float, tags["ModelPixelScaleTag"])
    if not (math.isfinite(sx) and sx == .25 and sx == sy):
        raise ValueError("square 0.25 metre cells required")
    if (meta.get("GTRasterTypeGeoKey") != 1 or meta.get("GTModelTypeGeoKey") != 1
            or meta.get("ProjLinearUnitsGeoKey") != 9001):
        raise ValueError("projected metre coordinates and PixelIsArea required")
    tie = tags["ModelTiepointTag"]
    if len(tie) != 6:
        raise ValueError("one explicit tiepoint required")
    origin = np.array([tie[3] - tie[0] * sx, tie[4] + tie[1] * sy], dtype=float)
    nodata = float(str(tags["GDAL_NODATA"]).rstrip("\0"))
    valid = np.isfinite(z) & (z != nodata)
    if np.count_nonzero(valid) < 3:
        raise ValueError("insufficient valid footprint")
    return z.astype(np.float64), valid, nodata, sx, origin, tags, meta


def principal_frame(valid, resolution, origin):
    r, c = np.nonzero(valid)
    points = np.column_stack((origin[0] + (c + .5) * resolution,
                              origin[1] - (r + .5) * resolution))
    center = points.mean(axis=0)
    eigenvalues, eigenvectors = np.linalg.eigh(np.cov(points - center, rowvar=False))
    if eigenvalues[-1] <= 1.05 * eigenvalues[0]:
        raise ValueError("footprint has no unambiguous principal long axis")
    ey = eigenvectors[:, -1]
    if ey[1] < 0 or (ey[1] == 0 and ey[0] < 0):
        ey = -ey
    ex = np.array([ey[1], -ey[0]])
    basis = np.column_stack((ex, ey))
    local = (points - center) @ basis
    half = np.array([resolution, resolution]) @ np.abs(basis) / 2
    lower = local.min(axis=0) - half
    upper = local.max(axis=0) + half
    return center, basis, lower, upper, eigenvalues


def sample_rotated(z, valid, nodata, resolution, origin, center, basis, lower, upper):
    ny = int(math.ceil((upper[1] - lower[1]) / resolution))
    nx = int(math.ceil((upper[0] - lower[0]) / resolution))
    if ny * nx > 2_000_000:
        raise ValueError("rotated raster exceeds preview cell budget")
    rr, cc = np.indices((ny, nx))
    qx = lower[0] + (cc + .5) * resolution
    qy = upper[1] - (rr + .5) * resolution
    wx = center[0] + basis[0, 0] * qx + basis[0, 1] * qy
    wy = center[1] + basis[1, 0] * qx + basis[1, 1] * qy
    sr = (origin[1] - wy) / resolution - .5
    sc = (wx - origin[0]) / resolution - .5
    nr, nc = np.floor(sr + .5).astype(int), np.floor(sc + .5).astype(int)
    inside = (nr >= 0) & (nr < z.shape[0]) & (nc >= 0) & (nc < z.shape[1])
    good = np.zeros((ny, nx), dtype=bool)
    good[inside] = valid[nr[inside], nc[inside]]
    r0, c0 = np.floor(sr).astype(int), np.floor(sc).astype(int)
    fr, fc = sr - r0, sc - c0
    numerator = np.zeros((ny, nx), dtype=np.float64)
    denominator = np.zeros((ny, nx), dtype=np.float64)
    for dr, wr in ((0, 1 - fr), (1, fr)):
        for dc, wc in ((0, 1 - fc), (1, fc)):
            ir, ic = r0 + dr, c0 + dc
            use = good & (ir >= 0) & (ir < z.shape[0]) & (ic >= 0) & (ic < z.shape[1])
            use[use] &= valid[ir[use], ic[use]]
            w = wr[use] * wc[use]
            numerator[use] += w * z[ir[use], ic[use]]
            denominator[use] += w
    if np.any(good & (denominator <= 0)):
        raise ValueError("valid target cell has no valid interpolation support")
    out = np.full((ny, nx), nodata, dtype=np.float64)
    out[good] = numerator[good] / denominator[good]
    if not np.all(np.isfinite(out[good])):
        raise ValueError("nonfinite resampled elevation")
    # Remove only empty outer rows/columns; keep all active footprint samples.
    r, c = np.nonzero(good)
    rs, cs = slice(int(r.min()), int(r.max()) + 1), slice(int(c.min()), int(c.max()) + 1)
    xmin, ymax = lower[0] + cs.start * resolution, upper[1] - rs.start * resolution
    return out[rs, cs], good[rs, cs], float(xmin), float(ymax)


def model_transform(center, basis, xmin, ymax, resolution):
    corner = center + basis @ np.array([xmin, ymax])
    a = np.eye(4, dtype=np.float64)
    a[:2, 0] = resolution * basis[:, 0]
    a[:2, 1] = -resolution * basis[:, 1]
    a[:2, 3] = corner
    return a


def write_tiff(path, z, tags, transform, description):
    extra = [(34264, "d", 16, tuple(transform.ravel()), False)]
    for name, code, dtype in (("GeoKeyDirectoryTag", 34735, "H"),
                              ("GeoDoubleParamsTag", 34736, "d"),
                              ("GeoAsciiParamsTag", 34737, "s"),
                              ("GDAL_NODATA", 42113, "s")):
        if name in tags:
            value = tags[name]
            if dtype != "s" and np.isscalar(value):
                value = (value,)
            extra.append((code, dtype, 0 if dtype == "s" else len(value), value, False))
    tifffile.imwrite(path, z, photometric="minisblack", metadata=None,
                     description=json.dumps(description, sort_keys=True),
                     compression="deflate", extratags=extra)


def plot_preview(path, original, original_valid, rotated, mask, cropped, crop_mask,
                 original_origin, center, basis, xmin, ymax, crop_xmin, resolution, keep_rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import Normalize
    from matplotlib.patches import Rectangle

    zlo, zhi = float(original[original_valid].min()), float(original[original_valid].max())
    norm = Normalize(zlo, zhi)
    fig, axes = plt.subplots(1, 3, figsize=(16, 9), layout="constrained")
    fig.get_layout_engine().set(rect=(0, .04, 1, .96))
    original_extent = (original_origin[0] - center[0], original_origin[0] - center[0] + original.shape[1] * resolution,
                       original_origin[1] - center[1] - original.shape[0] * resolution, original_origin[1] - center[1])
    rotated_extent = (xmin, xmin + rotated.shape[1] * resolution, ymax - rotated.shape[0] * resolution, ymax)
    crop_extent = (crop_xmin, crop_xmin + cropped.shape[1] * resolution, ymax - cropped.shape[0] * resolution, ymax)
    panels = [(original, original_valid, original_extent, "Avalanche-relaxed source", np.array([0., 1.])),
              (rotated, mask, rotated_extent, "Rotated full domain", basis.T @ np.array([0., 1.])),
              (cropped, crop_mask, crop_extent, "Retained upper two-thirds", basis.T @ np.array([0., 1.]))]
    for i, (ax, (a, m, extent, title, north)) in enumerate(zip(axes, panels)):
        ax.set_facecolor("#e7ebef")
        im = ax.imshow(np.ma.array(a, mask=~m), origin="upper", extent=extent, cmap="terrain", norm=norm,
                       interpolation="nearest", rasterized=True)
        xs = np.linspace(extent[0] + resolution / 2, extent[1] - resolution / 2, a.shape[1])
        ys = np.linspace(extent[3] - resolution / 2, extent[2] + resolution / 2, a.shape[0])
        ax.contour(xs, ys, np.ma.array(a, mask=~m), levels=np.arange(math.ceil(zlo), math.floor(zhi) + 1),
                   colors="black", linewidths=.35, alpha=.3)
        ax.set_title(f"{title}\n{a.shape[1]} columns × {a.shape[0]} rows; {int(m.sum()):,} active cells", fontsize=11)
        ax.set_xlabel("Easting offset (m)" if i == 0 else "Principal-frame X (m)")
        ax.set_ylabel("Northing offset (m)" if i == 0 else "Principal-frame Y (m)")
        ax.set_aspect("equal")
        ax.grid(alpha=.18)
        length = min(extent[1] - extent[0], extent[3] - extent[2]) * .11
        anchor = np.array([extent[1] - (extent[1] - extent[0]) * .15, extent[2] + (extent[3] - extent[2]) * .1])
        ax.annotate("N", xy=anchor + north * length, xytext=anchor,
                    arrowprops=dict(arrowstyle="-|>", color="#a31d27", lw=1.7),
                    fontsize=11, fontweight="bold", color="#a31d27", ha="center", va="top",
                    annotation_clip=False)
    cut = ymax - keep_rows * resolution
    axes[1].add_patch(Rectangle((rotated_extent[0], rotated_extent[2]), rotated_extent[1] - rotated_extent[0],
                               cut - rotated_extent[2], facecolor="#4d5664", alpha=.48, hatch="//", edgecolor="white"))
    axes[1].axhline(cut, color="#c11f2c", lw=1.8, linestyle="--")
    axes[1].text(.03, .025, "Lower third excluded", transform=axes[1].transAxes,
                 color="white", fontsize=10, bbox=dict(facecolor="#263342", alpha=.85, edgecolor="none"))
    angle = math.degrees(math.atan2(basis[0, 1], basis[1, 1]))
    saved = 100 * (1 - cropped.size / original.size)
    fig.suptitle(f"Moab terrain preview — long axis aligned with raster Y\n"
                 f"Grid Y azimuth {angle:.2f}° clockwise from source grid north | {resolution:.2f} m cells | "
                 f"cropped rectangle {saved:.1f}% smaller than source", fontsize=14)
    fig.colorbar(im, ax=list(axes), label="Elevation (m)", shrink=.72, pad=.025)
    fig.text(.5, .01, "Geographic reference preserved in rotated GeoTIFF affine. Red dashed line marks the crop. "
             "Rotation resamples elevations once; cropping adds no interpolation. No new model run.",
             ha="center", fontsize=9)
    fig.savefig(path, dpi=170)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("source", type=Path)
    ap.add_argument("output_directory", type=Path)
    args = ap.parse_args()
    source = args.source.resolve(strict=True)
    source_hash = sha256(source)
    outdir = args.output_directory.resolve()
    outdir.mkdir(parents=True, exist_ok=False)
    z, valid, nodata, resolution, origin, tags, crs = read_source(source)
    center, basis, lower, upper, eig = principal_frame(valid, resolution, origin)
    full, mask, xmin, ymax = sample_rotated(z, valid, nodata, resolution, origin, center, basis, lower, upper)
    keep = int(math.ceil(2 * full.shape[0] / 3))
    crop_mask = mask[:keep]
    c = np.nonzero(crop_mask)[1]
    c0, c1 = int(c.min()), int(c.max()) + 1
    cropped, crop_mask = full[:keep, c0:c1], crop_mask[:, c0:c1]
    crop_xmin = xmin + c0 * resolution
    full_affine = model_transform(center, basis, xmin, ymax, resolution)
    crop_affine = model_transform(center, basis, crop_xmin, ymax, resolution)
    stem = source.stem
    names = {"rotated": stem + "_rotated.tif", "reduced": stem + "_rotated_top2of3.tif",
             "preview": stem + "_rotated_top2of3_preview.png", "receipt": stem + "_rotation.json"}
    common = dict(source=str(source), source_sha256=source_hash, source_dtype="float64",
                  helper_sha256=sha256(__file__), resolution_m=resolution,
                  north_reference="original projected UTM grid north; no geodetic convergence correction",
                  coordinate_policy="principal-axis raster with original projected CRS and true rotated affine",
                  resampling="nearest-cell validity mask; valid-only normalized bilinear elevation; no NoData contribution",
                  combined_restart=False, avalanche_relaxation_repeated=False, new_model_run=False)
    write_tiff(outdir / names["rotated"], full, tags, full_affine, dict(common, kind="rotated_full"))
    write_tiff(outdir / names["reduced"], cropped, tags, crop_affine,
               dict(common, kind="rotated_upper_two_thirds", keep_rows=keep, source_rows=full.shape[0], crop_columns=[c0, c1]))
    plot_preview(outdir / names["preview"], z, valid, full, mask, cropped, crop_mask,
                 origin, center, basis, xmin, ymax, crop_xmin, resolution, keep)
    if sha256(source) != source_hash:
        raise ValueError("source changed during preprocessing")
    record = dict(common, schema="masy.rotated_terrain_preview.v1", crs=crs, nodata=nodata,
                  principal_center_world_xy=center.tolist(), local_basis_columns_world_xy=basis.tolist(),
                  grid_y_azimuth_clockwise_from_north_deg=math.degrees(math.atan2(basis[0, 1], basis[1, 1])),
                  principal_eigenvalues=eig.tolist(),
                  crop_rule="upper ceil(2*rows/3) rows of compact rotated raster; trim empty outer columns only",
                  crop_window_in_rotated_rc=[0, keep, c0, c1],
                  source=dict(path=str(source), shape=list(z.shape), cells=int(z.size), active_cells=int(valid.sum()), sha256=source_hash),
                  rotated=dict(shape=list(full.shape), cells=int(full.size), active_cells=int(mask.sum()), transform=full_affine.tolist()),
                  reduced=dict(shape=list(cropped.shape), cells=int(cropped.size), active_cells=int(crop_mask.sum()), transform=crop_affine.tolist()),
                  artifacts={k:dict(file=n, sha256=sha256(outdir/n), bytes=(outdir/n).stat().st_size)
                             for k, n in names.items() if k != "receipt"})
    (outdir / names["receipt"]).write_text(json.dumps(record, indent=2) + "\n")
    print(json.dumps(record, indent=2))


if __name__ == "__main__":
    main()
