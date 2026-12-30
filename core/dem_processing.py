"""DEM co-registration, dh outlier filtering and hypsometric gap filling."""

import os
import logging
import datetime
import numpy as np
import geopandas as gpd
import rasterio
import xdem
from rasterio.features import rasterize
from geoutils import Vector
from xdem import dDEM, DEM
from xdem.coreg import NuthKaab, ICP, VerticalShift, Deramp, AffineCoreg, CoregPipeline
from xdem.spatialstats import nmad

COREG_MIN_SLOPE_DEG = 1.0
COREG_MAX_HORIZONTAL_SHIFT_PX = 10.0


def check_same_grid(ref_dem_path, align_dem_path):
    with rasterio.open(ref_dem_path) as r, rasterio.open(align_dem_path) as a:
        results = {
            "CRS": r.crs == a.crs,
            "Shape": r.shape == a.shape,
            "Transform": r.transform.almost_equals(a.transform, precision=1e-6),
        }
        values = {
            "CRS": (r.crs, a.crs),
            "Shape": (f"{r.shape[0]}×{r.shape[1]}", f"{a.shape[0]}×{a.shape[1]}"),
            "Transform": (f"pixel {r.res[0]:g} m, corner ({r.transform.c:.3f}, {r.transform.f:.3f})",
                          f"pixel {a.res[0]:g} m, corner ({a.transform.c:.3f}, {a.transform.f:.3f})"),
        }
    lines = []
    for key, ok in results.items():
        if ok:
            lines.append(f"{key}: ✓ OK")
        else:
            lines.append(f"{key}: ✗ Mismatch (reference {values[key][0]} vs to-be-aligned {values[key][1]})")
    return all(results.values()), results, "\n".join(lines)


def stable_terrain_mask(ref: DEM, unstable_shp: str = "", glacier_shp: str = ""):
    excluded = np.zeros(ref.shape, dtype=bool)
    used = False
    for label, path in (("Unstable terrain", unstable_shp), ("Glacier", glacier_shp)):
        if not path:
            continue
        if not os.path.isfile(path):
            raise FileNotFoundError(f"{label} shapefile not found: '{path}'")
        excluded |= np.asarray(Vector(path).create_mask(raster=ref, as_array=True), dtype=bool).squeeze()
        used = True
    return ~excluded if used else None


def _log_coreg_shifts(pipeline):
    steps = pipeline.pipeline if isinstance(pipeline, CoregPipeline) else [pipeline]
    lines = []
    for i, step in enumerate(steps, start=1):
        name = type(step).__name__
        if isinstance(step, AffineCoreg):
            dx, dy, dz = step.to_translations()
            lines.append(f"step {i} ({name}): shift east = {dx:.3f} m, north = {dy:.3f} m, vertical = {dz:.3f} m")
        else:
            lines.append(f"step {i} ({name}): fitted (not a translation)")
        logging.info(f"Co-registration {lines[-1]}")
    return lines


def _check_coreg_shifts(pipeline, pixel_size):
    steps = pipeline.pipeline if isinstance(pipeline, CoregPipeline) else [pipeline]
    dx_total, dy_total = 0.0, 0.0
    for step in steps:
        if isinstance(step, AffineCoreg):
            dx, dy, _ = step.to_translations()
            dx_total += float(dx)
            dy_total += float(dy)
    shift_m = float(np.hypot(dx_total, dy_total))
    limit_m = COREG_MAX_HORIZONTAL_SHIFT_PX * pixel_size
    if not np.isfinite(shift_m) or shift_m > limit_m:
        raise ValueError(
            f"Co-registration failed: total horizontal shift {shift_m:.1f} m (east {dx_total:.1f} m, "
            f"north {dy_total:.1f} m) exceeds {limit_m:.0f} m ({COREG_MAX_HORIZONTAL_SHIFT_PX:.0f} pixels). "
            f"Check the stable terrain (lakes, clouds, snow, DEM blunders) or try another algorithm."
        )


def coregister_dems(ref_dem_path, align_dem_path, method, unstable_shp="", glacier_shp=""):
    ref = DEM(ref_dem_path)
    align = DEM(align_dem_path)

    if method == "Nuth & Kaab (NK)":
        pipeline = NuthKaab()
    elif method == "Iterative Closest Point (ICP)":
        pipeline = ICP()
    elif method == "NK + Deramp (polynomial order = 1)":
        pipeline = NuthKaab() + Deramp(poly_order=1)
    elif method == "NK + Deramp (polynomial order = 2)":
        pipeline = NuthKaab() + Deramp(poly_order=2)
    elif method == "NK + Deramp (polynomial order = 3)":
        pipeline = NuthKaab() + Deramp(poly_order=3)
    elif method == "ICP + NK":
        pipeline = ICP() + NuthKaab()
    elif method == "NK + ICP":
        pipeline = NuthKaab() + ICP()
    elif method == "Vertical Shift (VS) + NK":
        pipeline = VerticalShift() + NuthKaab()
    elif method == "VS + NK + Deramp (polynomial order = 1)":
        pipeline = VerticalShift() + NuthKaab() + Deramp(poly_order=1)
    elif method == "VS + NK + Deramp (polynomial order = 2)":
        pipeline = VerticalShift() + NuthKaab() + Deramp(poly_order=2)
    elif method == "VS + NK + Deramp (polynomial order = 3)":
        pipeline = VerticalShift() + NuthKaab() + Deramp(poly_order=3)
    elif method == "VS + ICP + NK":
        pipeline = VerticalShift() + ICP() + NuthKaab()
    elif method == "VS + ICP + NK + Deramp (polynomial order = 1)":
        pipeline = VerticalShift() + ICP() + NuthKaab() + Deramp(poly_order=1)
    elif method == "VS + ICP + NK + Deramp (polynomial order = 2)":
        pipeline = VerticalShift() + ICP() + NuthKaab() + Deramp(poly_order=2)
    elif method == "VS + ICP + NK + Deramp (polynomial order = 3)":
        pipeline = VerticalShift() + ICP() + NuthKaab() + Deramp(poly_order=3)
    else:
        raise ValueError(f"Unsupported co-registration method: {method}")

    inlier_mask = stable_terrain_mask(ref, unstable_shp, glacier_shp)
    if inlier_mask is None:
        logging.warning("⚠️ No unstable terrain or glacier shapefile given: co-registration uses all pixels.")
        inlier_mask = np.ones(ref.shape, dtype=bool)
    elif not unstable_shp:
        logging.warning("⚠️ No unstable terrain shapefile given: co-registration excludes only the assessed glaciers.")

    slope = np.ma.filled(xdem.terrain.slope(ref).data.astype(float), np.nan).squeeze()
    flat = slope < COREG_MIN_SLOPE_DEG
    inlier_mask = np.logical_and(inlier_mask, ~flat)

    valid = np.isfinite(np.ma.filled(ref.data.astype(float), np.nan)).squeeze()
    n_valid = int(np.count_nonzero(valid))
    n_stable = int(np.count_nonzero(valid & inlier_mask))
    logging.info(f"Co-registration on stable terrain: {n_stable} of {n_valid} valid reference DEM pixels "
                 f"({100 * n_stable / max(n_valid, 1):.1f} %); "
                 f"{int(np.count_nonzero(valid & flat))} pixels with slope < {COREG_MIN_SLOPE_DEG}° excluded")

    pipeline.fit(reference_elev=ref, to_be_aligned_elev=align, inlier_mask=inlier_mask,
                 random_state=42)
    shift_lines = _log_coreg_shifts(pipeline)
    _check_coreg_shifts(pipeline, pixel_size=max(abs(ref.res[0]), abs(ref.res[1])))
    aligned_corrected = pipeline.apply(align)

    dh_after_coreg = aligned_corrected - ref
    return dh_after_coreg, shift_lines


def to_xdem_dem(elev_input, like_dem: DEM):
    if isinstance(elev_input, DEM):
        return elev_input

    if isinstance(elev_input, str):
        return DEM(elev_input)

    if isinstance(elev_input, rasterio.io.DatasetReader):
        return DEM.from_array(
            data=elev_input.read(1),
            transform=elev_input.transform,
            crs=elev_input.crs,
            nodata=elev_input.nodata,
        )

    if isinstance(elev_input, np.ndarray):
        return DEM.from_array(
            data=elev_input,
            transform=like_dem.transform,
            crs=like_dem.crs,
            nodata=np.nan
        )

    raise ValueError("Unsupported input type for elevation_dem.")


def remove_nmad_outliers_elev_binned(
    dem_diff: DEM,
    elevation_dem,
    glacier_shapefile: str,
    global_nmad_factor: float = 6.0,
    glacier_nmad_factor: float = 6.0,
    bin_size: float = 100.0,
    unstable_shapefile: str = "",
) -> DEM:
    elevation_dem = to_xdem_dem(elevation_dem, like_dem=dem_diff)

    arr = np.ma.array(dem_diff.data, copy=True)
    elev_arr = np.ma.array(elevation_dem.data, copy=False)

    base_mask = np.ma.getmaskarray(arr)
    elev_mask = np.ma.getmaskarray(elev_arr)

    common_invalid = np.logical_or(base_mask, elev_mask)
    arr.mask = common_invalid
    elev_arr.mask = common_invalid

    gdf = gpd.read_file(glacier_shapefile).to_crs(dem_diff.crs)

    glacier_mask = rasterize(
        [(geom, 1) for geom in gdf.geometry if geom.is_valid],
        out_shape=dem_diff.shape,
        transform=dem_diff.transform,
        fill=0,
        dtype="uint8",
    ).astype(bool)

    glacier_valid = np.logical_and(glacier_mask, ~common_invalid)
    unstable_mask = np.zeros(dem_diff.shape, dtype=bool)
    if unstable_shapefile:
        gdf_u = gpd.read_file(unstable_shapefile).to_crs(dem_diff.crs)
        unstable_mask = rasterize(
            [(geom, 1) for geom in gdf_u.geometry if geom.is_valid],
            out_shape=dem_diff.shape, transform=dem_diff.transform, fill=0, dtype="uint8",
        ).astype(bool)
    stable_mask = np.logical_and.reduce((~glacier_mask, ~unstable_mask, ~common_invalid))

    global_outliers = np.zeros(arr.shape, bool)

    if np.any(stable_mask):
        stable_dh = np.ma.array(arr, mask=~stable_mask)
        nmad_stable = nmad(stable_dh)

        if not (np.ma.is_masked(nmad_stable) or np.isnan(nmad_stable) or nmad_stable == 0):
            med_stable = float(np.ma.median(stable_dh))
            global_outliers = np.logical_and(
                stable_mask, np.abs(arr - med_stable) > (global_nmad_factor * nmad_stable)
            )

    combined_mask = np.logical_or(common_invalid, global_outliers)

    glacier_outliers = np.zeros(arr.shape, bool)

    if np.any(glacier_valid):
        glacier_elev = np.ma.array(elev_arr, mask=~glacier_valid)
        min_elev = float(np.floor(glacier_elev.min() / bin_size) * bin_size)
        max_elev = float(np.ceil(glacier_elev.max() / bin_size) * bin_size)
        bins = np.arange(min_elev, max_elev + bin_size, bin_size)

        for z0, z1 in zip(bins[:-1], bins[1:]):
            bin_mask = np.logical_and.reduce((
                glacier_valid,
                elev_arr >= z0,
                elev_arr < z1
            ))

            if not np.any(bin_mask):
                continue

            dh_bin = np.ma.array(arr, mask=~bin_mask)
            nmad_bin = nmad(dh_bin)

            if np.ma.is_masked(nmad_bin) or np.isnan(nmad_bin) or nmad_bin == 0:
                continue

            med_bin = float(np.ma.median(dh_bin))
            glacier_outliers |= np.logical_and(
                bin_mask,
                np.abs(arr - med_bin) > glacier_nmad_factor * nmad_bin
            )

    combined_mask |= glacier_outliers

    filtered = DEM.from_array(
        data=np.ma.array(arr, mask=combined_mask),
        transform=dem_diff.transform,
        crs=dem_diff.crs,
        nodata=np.nan
    )

    return filtered


def glacier_abs_filter(dem_diff: DEM, glacier_shapefile: str, abs_threshold: float) -> DEM:
    filtered_dh = dem_diff.copy()
    filtered_dh.nodata = np.nan

    glacier_vector = Vector(glacier_shapefile)

    glacier_mask = glacier_vector.create_mask(filtered_dh).data.data

    mask_neg_extreme = glacier_mask & (filtered_dh.data.data < -abs_threshold)
    filtered_dh.data.data[mask_neg_extreme] = np.nan

    mask_pos_extreme = glacier_mask & (filtered_dh.data.data > abs_threshold)
    filtered_dh.data.data[mask_pos_extreme] = np.nan

    filtered_dh.data.mask = np.ma.getmaskarray(dem_diff.data) | np.isnan(filtered_dh.data.data)

    return filtered_dh


def interpolate_missing_values(dh: DEM, ref_dem: DEM, glacier_mask: Vector, method: str, start_date: datetime.date, end_date: datetime.date) -> dDEM:
    if method == "local_hypsometric" or method.startswith("local_hypsometric"):
        raise ValueError("Local hypsometric interpolation is not available in this version (future version). "
                         "Please use regional_hypsometric.")
    if method not in ["regional_hypsometric", "local_hypsometric"]:
        raise ValueError(f"Unsupported interpolation method: {method}")

    ddem_obj = dDEM(dh, start_time=start_date, end_time=end_date)

    if method == "regional_hypsometric":
        interpolated = _regional_hypsometric_no_extrapolation(ddem_obj, ref_dem, glacier_mask)
    else:
        interpolated = ddem_obj.interpolate(method=method, reference_elevation=ref_dem, mask=glacier_mask)

    return ddem_obj.copy(new_array=interpolated)


def _regional_hypsometric_no_extrapolation(ddem_obj, ref_dem, glacier_mask):
    import scipy.interpolate
    from geoutils.raster.array import get_array_and_mask

    ref = ref_dem.reproject(ddem_obj, silent=True)
    mask = np.asarray(glacier_mask.create_mask(ddem_obj, as_array=True)).reshape(ddem_obj.data.shape)

    ddem, ddem_nan = get_array_and_mask(ddem_obj.data)
    dem, dem_nan = get_array_and_mask(ref.data)
    ddem, ddem_nan, dem, dem_nan = ddem.squeeze(), ddem_nan.squeeze(), dem.squeeze(), dem_nan.squeeze()

    inlier = mask & ~ddem_nan & ~dem_nan
    if not np.any(inlier):
        logging.warning("⚠️ No measured glacier pixels: hypsometric gap filling skipped.")
        return np.ma.masked_array(ddem, mask=ddem_nan)

    gradient = xdem.volume.hypsometric_binning(ddem[inlier], dem[inlier])
    gradient = xdem.volume.interpolate_hypsometric_bins(gradient)
    x = np.asarray(gradient.index.mid, dtype=float)
    y = gradient["value"].values.astype(float)
    order = np.argsort(x)
    x, y = x[order], y[order]

    model = scipy.interpolate.interp1d(x, y, bounds_error=False, fill_value=(y[0], y[-1]))

    idealized = np.full_like(dem, np.nan, dtype=float)
    idealized[mask] = model(dem[mask])
    filled = np.where(ddem_nan & mask, idealized, ddem)

    n_out = int(np.count_nonzero(ddem_nan & mask & ~dem_nan & ((dem < x[0]) | (dem > x[-1]))))
    logging.info(f"Regional hypsometric: measured band centres {x[0]:.0f}-{x[-1]:.0f} m; "
                 f"{n_out} gap pixels outside this range got the edge-band value (no extrapolation)")

    return np.ma.masked_array(filled, mask=~np.isfinite(filled))