"""Elevation change uncertainty (heteroscedasticity + spatial correlation) and SRTM penetration error."""

import logging
import numpy as np
import pandas as pd
import geopandas as gpd
import rasterio
from rasterio import features
from rasterio.warp import reproject, Resampling
import xdem
from xdem import DEM
from geoutils import Vector


def estimate_uncertainty(dh, ref_dem_path, unstable_path, glacier_shp, hetero_variables, spatial_models):
    slope, aspect, curvature = DEM(ref_dem_path).get_terrain_attribute(attribute=["slope", "aspect", "curvature"])

    def compute_df_h():
        ref = DEM(ref_dem_path)
        if unstable_path:
            mask = ~Vector(unstable_path).create_mask(ref).data
        else:
            mask = np.ones_like(ref.data, dtype=bool)

        dh_arr = dh.data[mask]
        var_map = {"slope": slope[mask], "aspect": aspect[mask], "curvature": curvature[mask]}
        bins = {
            "slope": np.linspace(0, 90, 10),
            "aspect": np.linspace(0, 360, 10),
            "curvature": np.linspace(-10, 10, 10)
        }

        list_var = [var_map[v] for v in hetero_variables]
        list_bins = [bins[v] for v in hetero_variables]

        return xdem.spatialstats.nd_binning(
            dh_arr,
            list_var=list_var,
            list_var_names=hetero_variables,
            statistics=["count", xdem.spatialstats.nmad],
            list_var_bins=list_bins
        )

    df_h = compute_df_h()

    sig_dh_func = xdem.spatialstats.interp_nd_binning(df_h, list_var_names=hetero_variables)
    topo_data = {"slope": slope.data, "aspect": aspect.data, "curvature": curvature.data}
    input_list = [topo_data[v].ravel() for v in hetero_variables]

    if len(input_list) == 1:
        xi = input_list[0][:, np.newaxis]
    else:
        xi = np.stack(input_list, axis=-1)

    sig_dh_flat = sig_dh_func(xi)
    sig_dh_arr = sig_dh_flat.reshape(dh.shape)

    sig_dh = dh.copy(new_array=sig_dh_arr)

    z_dh_arr = dh.data / sig_dh.data
    z_dh = dh.copy(new_array=z_dh_arr)

    if unstable_path:
        mask = ~Vector(unstable_path).create_mask(dh).data
        z_dh.set_mask(~mask)

    z_vals = np.ma.filled(np.ma.asarray(z_dh.data, dtype=float), np.nan)
    z_vals = z_vals[np.isfinite(z_vals)]
    z_scale = float(xdem.spatialstats.nmad(z_vals)) if z_vals.size > 0 else np.nan
    logging.info(f"NMAD of standardized dh (z) on stable terrain: {z_scale:.3f}")
    if np.isfinite(z_scale) and z_scale > 0:
        z_dh = z_dh.copy(new_array=z_dh.data / z_scale)
        sig_dh = sig_dh.copy(new_array=sig_dh.data * z_scale)
    else:
        logging.warning("⚠️ Could not compute NMAD of z_dh; uncertainty not rescaled.")

    df_vgm = xdem.spatialstats.sample_empirical_variogram(
        z_dh, subsample=1000, n_variograms=5, random_state=42
    )
    func_sum_vgm, params_variogram_model = xdem.spatialstats.fit_sum_model_variogram(
        list_models=spatial_models,
        empirical_variogram=df_vgm
    )

    gvec = Vector(glacier_shp)
    ds = gvec.ds
    use_rgi = "rgi_id" in ds.columns
    glacier_ids = ds["rgi_id"].tolist() if use_rgi else [f"G{i+1}" for i in range(len(ds))]

    rgi_ids, elevation_changes, uncertainties = [], [], []

    for k, gid in enumerate(glacier_ids):
        outline = Vector(ds[ds["rgi_id"] == gid]) if use_rgi else Vector(ds.iloc[[k]])
        mask = outline.create_mask(dh)

        mean_sig = np.nanmean(sig_dh[mask])
        neff = xdem.spatialstats.number_effective_samples(
            area=outline, params_variogram_model=params_variogram_model, rasterize_resolution=50,
            random_state=42,
        )
        sig_dh_brom = mean_sig / np.sqrt(neff)
        dh_brom = np.nanmean(dh[mask])

        rgi_ids.append(gid)
        elevation_changes.append(dh_brom)
        uncertainties.append(sig_dh_brom)

    df_uncertainty = pd.DataFrame({
        "RGI_ID": rgi_ids,
        "Elevation_Change": elevation_changes,
        "Uncertainty": uncertainties
    })

    return sig_dh, z_dh, df_vgm, func_sum_vgm, df_uncertainty, z_scale


def compute_penetration_uncertainty(penetration_map_path, dh, glacier_shp, all_glaciers_shp=""):
    gdf = gpd.read_file(glacier_shp)
    n_glaciers = len(gdf)

    if not penetration_map_path:
        return [0.0] * n_glaciers

    dst_shape = dh.shape
    pen = np.full(dst_shape, np.nan, dtype=np.float32)
    with rasterio.open(penetration_map_path) as src:
        src_data = src.read(1).astype(np.float32)
        if src.nodata is not None:
            src_data[src_data == src.nodata] = np.nan
        reproject(
            source=src_data,
            destination=pen,
            src_transform=src.transform,
            src_crs=src.crs,
            src_nodata=np.nan,
            dst_transform=dh.transform,
            dst_crs=dh.crs,
            dst_nodata=np.nan,
            resampling=Resampling.bilinear,
        )
    pen = np.abs(pen)

    def _mask_for(geoms):
        return features.rasterize(
            [(g, 1) for g in geoms if g is not None],
            out_shape=dst_shape, transform=dh.transform, fill=0, dtype="uint8"
        ).astype(bool)

    def _mean_inside(mask):
        vals = pen[mask]
        vals = vals[np.isfinite(vals)]
        return float(np.mean(vals)) if vals.size > 0 else np.nan

    gdf = gdf.to_crs(dh.crs)

    fallback = np.nan
    if all_glaciers_shp:
        try:
            all_gdf = gpd.read_file(all_glaciers_shp).to_crs(dh.crs)
            fallback = _mean_inside(_mask_for(all_gdf.geometry))
            if np.isfinite(fallback):
                logging.info(f"SRTM penetration error fallback (all glaciers in tile): {fallback:.3f} m")
        except Exception as e:
            logging.warning(f"⚠️ Could not use 'All Glaciers in Tile' shapefile for penetration fallback: {e}")
    if not np.isfinite(fallback):
        fallback = _mean_inside(_mask_for(gdf.geometry))
        if np.isfinite(fallback):
            logging.info(f"SRTM penetration error fallback (assessed glaciers): {fallback:.3f} m")
    if not np.isfinite(fallback):
        logging.warning("⚠️ SRTM penetration error map has no valid pixels over any glacier. Using 0 m.")
        fallback = 0.0

    values = []
    for k in range(n_glaciers):
        value = _mean_inside(_mask_for([gdf.geometry.iloc[k]]))
        if not np.isfinite(value):
            gid = gdf["rgi_id"].iloc[k] if "rgi_id" in gdf.columns else f"G{k+1}"
            logging.warning(f"⚠️ No valid penetration error pixels for glacier {gid}. Using fallback {fallback:.3f} m.")
            value = fallback
        values.append(value)

    logging.info(f"✅ SRTM penetration error per glacier (m): {[round(v, 3) for v in values]}")
    return values
