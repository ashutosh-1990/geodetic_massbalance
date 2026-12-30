"""Connects the GUI to the geodetic glacier mass balance pipeline:"""

import logging
import os
import rasterio
from geoutils import Vector
from xdem import DEM
from core.dem_processing import coregister_dems, remove_nmad_outliers_elev_binned, glacier_abs_filter, interpolate_missing_values
from core.dem_processing import check_same_grid
from core.dh_and_uncertainty import estimate_uncertainty, compute_penetration_uncertainty
from core.mass_balance import compute_geodetic_mass_balance


def validate_srtm_penetration_map(path):
    if not path:
        logging.info("ℹ️ No SRTM penetration error map provided.")
        return ""
    if not os.path.isfile(path):
        logging.warning(f"⚠️ SRTM penetration error map not found: '{path}'. Ignoring it.")
        return ""
    if not path.lower().endswith((".tif", ".tiff")):
        logging.warning(f"⚠️ SRTM penetration error map is not a .tif/.tiff file: '{path}'.")
    try:
        with rasterio.open(path) as src:
            logging.info(
                f"✅ SRTM penetration error map read: CRS={src.crs}, shape={src.shape}, "
                f"resolution={src.res}, nodata={src.nodata}"
            )
        return path
    except Exception as e:
        logging.warning(f"⚠️ Could not open SRTM penetration error map '{path}' as a raster: {e}. Ignoring it.")
        return ""


def _gap_fill_shares(dh_before_fill, dh_after_fill, glacier_shp):
    import numpy as np
    ds = Vector(glacier_shp).ds
    use_rgi = "rgi_id" in ds.columns
    ids = ds["rgi_id"].tolist() if use_rgi else list(range(len(ds)))

    def valid(r):
        a = np.ma.filled(np.ma.asarray(r.data).astype(float), np.nan).squeeze()
        return np.isfinite(a)

    v_before, v_after = valid(dh_before_fill), valid(dh_after_fill)
    measured, filled = [], []
    for k, gid in enumerate(ids):
        outline = Vector(ds[ds["rgi_id"] == gid]) if use_rgi else Vector(ds.iloc[[k]])
        m = np.asarray(outline.create_mask(dh_after_fill, as_array=True)).squeeze()
        n = max(int(m.sum()), 1)
        measured.append(100.0 * np.count_nonzero(m & v_before) / n)
        filled.append(100.0 * np.count_nonzero(m & ~v_before & v_after) / n)
    return measured, filled


def _check_shapefile_crs(ref_dem, shapefiles):
    import geopandas as gpd
    from pyproj import CRS
    with rasterio.open(ref_dem) as src:
        dem_crs = CRS.from_user_input(src.crs.to_wkt())
    problems = []
    for label, path in shapefiles:
        if not path:
            continue
        try:
            shp_crs = gpd.read_file(path, rows=1).crs
        except Exception as e:
            problems.append(f"• {label}: could not be read ({e})")
            continue
        if shp_crs is None:
            problems.append(f"• {label}: has no CRS (.prj file missing)")
        elif not CRS.from_user_input(shp_crs).equals(dem_crs):
            problems.append(f"• {label}: {CRS.from_user_input(shp_crs).to_string()}")
    if not problems:
        return ""
    return (f"These shapefiles are not in the reference DEM's CRS ({dem_crs.to_string()}):\n\n" + "\n".join(problems) +
            "\n\nPlease reproject them to the DEM's CRS (e.g. in QGIS) and run again.")


def _check_glacier_outlines(ref_dem, glacier_shp, min_coverage_pct=95.0):
    import numpy as np
    import geopandas as gpd
    from rasterio.features import rasterize
    gdf = gpd.read_file(glacier_shp)
    if "rgi_id" in gdf.columns:
        dup = sorted(gdf.loc[gdf["rgi_id"].duplicated(keep=False), "rgi_id"].astype(str).unique())
        if dup:
            return ("Duplicate rgi_id in the glacier shapefile:\n\n" + "\n".join("• " + d for d in dup) +
                    "\n\nPlease merge (dissolve) or rename them and run again."), []
    warnings_out = []
    with rasterio.open(ref_dem) as src:
        band = src.read(1, masked=True)
        valid = ~np.ma.getmaskarray(band) & np.isfinite(np.ma.filled(band.astype(float), np.nan))
        pix_area = abs(src.res[0] * src.res[1])
        gdf = gdf.to_crs(src.crs)
        for k, row in gdf.reset_index(drop=True).iterrows():
            gid = row["rgi_id"] if "rgi_id" in gdf.columns else f"G{k+1}"
            area = row.geometry.area if row.geometry is not None else 0.0
            if area <= 0:
                continue
            m = rasterize([(row.geometry, 1)], out_shape=src.shape, transform=src.transform,
                          fill=0, dtype="uint8").astype(bool)
            cov = min(100.0, 100.0 * np.count_nonzero(m & valid) * pix_area / area)
            if cov < min_coverage_pct:
                warnings_out.append(f"{gid}: only {cov:.0f} % of the outline is covered by the reference DEM; "
                                    f"its uncertainty is underestimated" + (" (no data: result will be NaN)" if cov == 0 else "") + ".")
    return "", warnings_out


def run_geodetic_pipeline(ref_dem, align_dem, unstable_shp, glacier_shp,
                          ref_date, align_date, coreg_algo, params,
                          heteroscedasticity, spatial_correlation,
                          interpolation_algo, glacier_filter_type,
                          canvas_frame=None, view_option=None, progress_callback=None, snowfall_estimates_df=None,
                          srtm_penetration_map="", all_glaciers_shp=""):
    log_dir = os.path.join(os.path.dirname(__file__), "..", "logs")
    os.makedirs(log_dir, exist_ok=True)
    log_file = os.path.join(log_dir, "geodetic_pipeline.log")

    logging.basicConfig(
        level=logging.INFO,
        format='[%(levelname)s] %(asctime)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S',
        handlers=[
            logging.FileHandler(log_file, mode='a', encoding='utf-8'),
            logging.StreamHandler()
        ],
        force=True
    )

    logging.info("=== Geodetic Mass Balance Pipeline Called ===")
    logging.info(f"Reference DEM: {ref_dem}")
    logging.info(f"To-be-aligned DEM: {align_dem}")
    logging.info(f"Coregistration Algorithm: {coreg_algo}")
    logging.info(f"Unstable Terrain Shapefile: {unstable_shp}")
    logging.info(f"Glacier Shapefile: {glacier_shp}")
    logging.info(f"SRTM Penetration Error Map: {srtm_penetration_map or 'Not provided'}")
    logging.info(f"All Glaciers in Tile Shapefile: {all_glaciers_shp or 'Not provided'}")
    logging.info(f"Reference Date: {ref_date}")
    logging.info(f"Aligned Date: {align_date}")
    logging.info(f"Model Parameters: {params}")
    logging.info(f"Elevation Heteroscedasticity: {heteroscedasticity}")
    logging.info(f"Spatial Correlation: {spatial_correlation}")
    logging.info(f"Interpolation Algorithm: {interpolation_algo}")
    logging.info(f"Glacier Filter Type for Interpolation: {glacier_filter_type}")
    logging.info(f"View Option: {view_option}")
    logging.info(f"Canvas Frame: {'Available' if canvas_frame else 'None'}")
    logging.info("=== End Input Log ===")

    if align_date <= ref_date:
        msg = (f"To-be-aligned DEM date ({align_date}) must be after the Reference DEM date ({ref_date}). "
               "Please check the two dates.")
        logging.error(f"❌ {msg}")
        return {"status": "error", "message": msg, "data": None}

    try:
        grid_ok, _, grid_details = check_same_grid(ref_dem, align_dem)
    except Exception as e:
        logging.exception(f"❌ Could not open the DEMs: {e}")
        return {"status": "error", "message": f"Could not open the DEMs: {e}", "data": None}
    if not grid_ok:
        msg = ("The two DEMs are not on the same grid:\n\n" + grid_details +
               "\n\nPlease resample the to-be-aligned DEM onto the reference DEM grid "
               "(e.g. in QGIS/GDAL) and run again.")
        logging.error(f"❌ {msg}")
        return {"status": "error", "message": msg, "data": None}
    logging.info("DEM grid check: ✓ same CRS, shape and transform")

    crs_msg = _check_shapefile_crs(ref_dem, [("Unstable Terrain", unstable_shp), ("Glaciers", glacier_shp),
                                             ("All Glaciers in Tile", all_glaciers_shp)])
    if crs_msg:
        logging.error(f"❌ {crs_msg}")
        return {"status": "error", "message": crs_msg, "data": None}
    logging.info("Shapefile CRS check: ✓ same CRS as the reference DEM")

    try:
        outline_msg, coverage_warnings = _check_glacier_outlines(ref_dem, glacier_shp)
    except Exception as e:
        logging.exception(f"❌ Could not check the glacier outlines: {e}")
        return {"status": "error", "message": f"Could not check the glacier outlines: {e}", "data": None}
    if outline_msg:
        logging.error(f"❌ {outline_msg}")
        return {"status": "error", "message": outline_msg, "data": None}
    for w in coverage_warnings:
        logging.warning(f"⚠️ {w}")
    logging.info(f"Glacier outline check: ✓ unique IDs; {len(coverage_warnings)} outline(s) with DEM coverage < 95 %")

    srtm_penetration_map = validate_srtm_penetration_map(srtm_penetration_map)

    try:
        if progress_callback: progress_callback(20, "Co-registering the DEMs...")
        dh_after_coreg, coreg_shift_lines = coregister_dems(ref_dem, align_dem, coreg_algo,
                                                            unstable_shp=unstable_shp, glacier_shp=glacier_shp)
        logging.info("✅ DEM co-registration completed (stable terrain only).")

        try:
            nmad_factor = float(params[0]) if params[0].strip() else 6.0
        except Exception:
            logging.warning(f"⚠️ Invalid NMAD value '{params[0]}'. Defaulting to 6.0.")
            nmad_factor = 6.0

        if progress_callback: progress_callback(40, "Filtering elevation changes...")
        dh_after_coreg_nmad = remove_nmad_outliers_elev_binned(dh_after_coreg, ref_dem, glacier_shapefile=glacier_shp, global_nmad_factor=nmad_factor, glacier_nmad_factor=nmad_factor,
                                                               unstable_shapefile=unstable_shp)
        logging.info(f"✅ NMAD filtering applied (factor = {nmad_factor})")

        try:
            abs_threshold = float(params[1]) if params[1].strip() else None
        except ValueError:
            logging.warning(f"⚠️ Invalid absolute threshold value '{params[1]}'. Skipping glacier absolute filter.")
            abs_threshold = None

        if abs_threshold is not None:
            dh_after_coreg_nmad_glacierfilter = glacier_abs_filter(dh_after_coreg_nmad, glacier_shp, abs_threshold)
            logging.info(f"✅ Glacier absolute filter applied (threshold = {abs_threshold})")
        else:
            dh_after_coreg_nmad_glacierfilter = None
            logging.info("ℹ️ Glacier absolute filtering skipped due to missing/invalid threshold value.")

        glacier_vector = Vector(glacier_shp)

        if glacier_filter_type == "absolute threshold filter" and dh_after_coreg_nmad_glacierfilter is not None:
            dh_for_interp = dh_after_coreg_nmad_glacierfilter
        else:
            logging.warning("Absolute threshold filter not applied. Falling back to NMAD filtered raster only.")
            dh_for_interp = dh_after_coreg_nmad

        ref_dem_obj = DEM(ref_dem)

        if progress_callback: progress_callback(60, "Interpolating missing values...")
        dh_interpolated = interpolate_missing_values(
            dh=dh_for_interp,
            ref_dem=ref_dem_obj,
            glacier_mask=glacier_vector,
            method=interpolation_algo,
            start_date=ref_date,
            end_date=align_date)

        hetero_vars = [v.strip() for v in heteroscedasticity.split(",")]
        spatial_models = [m.strip() for m in spatial_correlation.split(",")]

        if progress_callback: progress_callback(80, "Estimating uncertainty in mass balance ...")
        sig_dh, z_dh, df_vgm, func_sum_vgm, df_uncertainty, z_scale = estimate_uncertainty(
            dh_interpolated,
            ref_dem,
            unstable_shp,
            glacier_shp,
            hetero_vars,
            spatial_models
        )

        measured_pct, filled_pct = _gap_fill_shares(dh_for_interp, dh_interpolated, glacier_shp)
        df_uncertainty["Measured_Pct"] = measured_pct
        df_uncertainty["Gap_Filled_Pct"] = filled_pct
        logging.info(f"Gap-filled share per glacier (%): {[round(p, 1) for p in filled_pct]}")

        if srtm_penetration_map:
            if progress_callback: progress_callback(90, "Reading SRTM penetration error map ...")
            try:
                df_uncertainty["Penetration_Uncertainty_m"] = compute_penetration_uncertainty(
                    srtm_penetration_map, dh_interpolated, glacier_shp, all_glaciers_shp
                )
            except Exception as e:
                logging.warning(f"⚠️ SRTM penetration error could not be computed: {e}. Using 0 m.")
                df_uncertainty["Penetration_Uncertainty_m"] = 0.0
        else:
            df_uncertainty["Penetration_Uncertainty_m"] = 0.0

        if progress_callback: progress_callback(95, "Estimating mass balance of glaciers ...")
        df_mass_balance = compute_geodetic_mass_balance(
            df_uncertainty=df_uncertainty,
            ref_date=ref_date,
            align_date=align_date,
            ice_density_uniform=params[2],
            ice_density_uncertainty=params[3],
            integer_years=params[4],
            snowfall_estimates_df=snowfall_estimates_df
        )

    except Exception as e:
        logging.exception(f"❌ DEM processing failed: {e}")
        return {
            "status": "error",
            "message": f"DEM processing failed: {e}",
            "data": None
        }

    logging.info("✅ Pipeline completed successfully.\n")
    return {
        "status": "success",
        "message": "Mass balance estimation complete!",
        "data": {
            "dh_after_coreg": dh_after_coreg,
            "dh_after_coreg_nmad": dh_after_coreg_nmad,
            "dh_after_coreg_nmad_glacierfilter": dh_after_coreg_nmad_glacierfilter,
            "nmad_factor": nmad_factor,
            "abs_threshold": abs_threshold,
            "srtm_penetration_map": srtm_penetration_map,
            "dh_interpolated": dh_interpolated,
            "sig_dh": sig_dh,
            "z_dh": z_dh,
            "df_vgm": df_vgm,
            "func_sum_vgm": func_sum_vgm,
            "df_uncertainty": df_uncertainty,
            "df_mass_balance": df_mass_balance,
            "coreg_shift_lines": coreg_shift_lines,
            "z_scale": z_scale,
            "all_glaciers_shp": all_glaciers_shp,
            "spatial_models": spatial_models,
            "coverage_warnings": coverage_warnings,
        }
    }
