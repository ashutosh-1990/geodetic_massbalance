"""Save the text report, CSV summary, GeoTIFFs and figures of a pipeline run."""

import os
import re
import datetime
import logging
import numpy as np
import pandas as pd
import geopandas as gpd
import rasterio
from rasterio import open as rio_open
import matplotlib.pyplot as plt
from matplotlib.backends.backend_agg import FigureCanvasAgg as FigureCanvas
from geoutils import Vector
from xdem import DEM
from core import gui_plots


def clean_filename(name):
    return re.sub(r'[^a-zA-Z0-9_\-\(\)\[\]\s]', '', name).replace(" ", "_") + ".png"


def save_figure(fig, filepath):
    fig.tight_layout()
    FigureCanvas(fig)
    fig.savefig(filepath)
    plt.close(fig)


def save_raster(array, reference_raster_path, save_path, dtype=np.float32):
    with rio_open(reference_raster_path) as ref:
        profile = ref.profile.copy()
        profile.update(dtype=dtype, count=1, compress='lzw', nodata=np.nan)

        array_to_write = np.ma.filled(np.ma.asarray(array).astype(dtype), np.nan)

        with rasterio.open(save_path, 'w', **profile) as dst:
            dst.write(array_to_write, 1)


def save_all_figures_and_report(result, gui, save_dir):
    correction_applied = hasattr(gui, "snowfall_estimates_df")
    os.makedirs(save_dir, exist_ok=True)

    report_path = os.path.join(save_dir, "geodetic_mass_balance_report.txt")
    with open(report_path, "w") as f:
        f.write("GEODETIC GLACIER MASS BALANCE REPORT\n")
        f.write("=" * 40 + "\n")
        f.write(f"Date Generated: {datetime.datetime.now()}\n\n")
        f.write("INPUT PARAMETERS\n")
        f.write("-" * 20 + "\n")
        f.write(f"Reference DEM: {gui.ref_dem_path.get()}\n")
        f.write(f"Aligned DEM: {gui.align_dem_path.get()}\n")
        f.write(f"Unstable Terrain: {gui.get_path('unstable')}\n")
        f.write(f"Glacier Shapefile: {gui.glacier_path.get()}\n")
        f.write(f"SRTM Penetration Error Map:{gui.get_srtm_penetration_path() or 'Not provided'}\n")
        f.write(f"Reference Date: {gui.ref_date.get_date()}\n")
        f.write(f"Aligned Date: {gui.align_date.get_date()}\n")
        f.write(f"Co-registration: {gui.coreg_algo.get()}\n")
        f.write(f"Interpolation: {gui.interpolation_dropdown.get()}\n")
        f.write(f"Ice Density (Uniform): {gui.param_vars[2].get()}\n")
        f.write(f"Ice Density Uncertainty: {gui.param_vars[3].get()}\n")
        f.write(f"Heteroscedasticity: {gui.hetero_dropdown.get()}\n")
        f.write(f"Spatial Correlation: {gui.spatial_corr_dropdown.get()}\n")
        f.write(f"Integer Number of Years: {gui.param_vars[4].get()}\n")
        data = result.get("data", {}) or {}
        f.write(f"All Glaciers in Tile: {data.get('all_glaciers_shp') or 'Not provided'}\n")
        f.write(f"NMAD Filter Factor: {data.get('nmad_factor', gui.param_vars[0].get())}\n")
        thr = data.get("abs_threshold")
        f.write(f"Absolute Glacier Threshold (m): {thr if thr is not None else 'not applied'}\n")
        if correction_applied and "Snow Density (kg/m3)" in getattr(gui, "snowfall_estimates_df", {}):
            dens = sorted(set(gui.snowfall_estimates_df["Snow Density (kg/m3)"].astype(float)))
            f.write(f"Snow Density (kg/m3): {', '.join(f'{d:g}' for d in dens)}\n")
        f.write("\nRUN DIAGNOSTICS\n")
        f.write("-" * 20 + "\n")
        for line in data.get("coreg_shift_lines", []) or ["(not available)"]:
            f.write(f"Co-registration {line}\n")
        zs = data.get("z_scale")
        if zs is not None and np.isfinite(zs):
            f.write(f"NMAD of standardized dh (z) on stable terrain before rescaling: {zs:.3f} (1 = noise model fitted)\n")
        try:
            import xdem as _xdem
            xdem_version = _xdem.__version__
        except Exception:
            xdem_version = "unknown"
        f.write(f"xdem version: {xdem_version}; random seed: 42 (co-registration, variogram, effective samples)\n")
        cov_w = data.get("coverage_warnings") or []
        f.write("Glacier outline coverage by the reference DEM: " + ("all >= 95 %\n" if not cov_w else "\n"))
        for w in cov_w:
            f.write(f"  WARNING {w}\n")
        f.write("\n")
        f.write("Elevation change (m) results represent total change for the entire time period of analysis \n")
        f.write("Mass balance (m.w.e per annum) results are annual rate of change \n")
        f.write("Measured_Pct / Gap_Filled_Pct: share of each glacier's pixels with measured dh / filled by hypsometric interpolation.\n")
        f.write("Regional hypsometric filling: one dh-elevation curve from all assessed glaciers; below/above the measured "
                "elevations the lowest/highest band value is used (no extrapolation).\n")

        if correction_applied:
            f.write("Snow bias and seasonality correction applied to individual glaciers using ERA5 data and/or manual intervention at mass balance level only.\n")
            f.write("Snow bias and seasonality corrections are applied without an associated uncertainty (no independent snowfall observations available to quantify ERA5-Land errors); reported uncertainties do not include these corrections.\n")

        penetration_used = gui.get_srtm_penetration_path() != "" and \
            "MB_Unc_Penetration" in result["data"]["df_mass_balance"].columns and \
            np.nansum(result["data"]["df_mass_balance"]["MB_Unc_Penetration"]) > 0
        f.write("Mass balance uncertainty = sqrt(topographic^2 + density^2 + SRTM penetration^2), combined at mass balance level.\n")
        f.write("Note: the per-glacier topographic uncertainty depends on the variogram fit (5000 sampled points, "
                "short + long range model); the long-range part is poorly constrained, so these uncertainties are "
                "indicative (about a factor of 2).\n")
        f.write("Note: gap-filled pixels are given the same error as measured pixels, so the uncertainty of glaciers "
                "with a large Gap_Filled_Pct is underestimated.\n")
        if penetration_used:
            f.write("SRTM penetration error included: per-glacier mean of the error map, treated as systematic (not reduced by effective sample size).\n")
        else:
            f.write("SRTM penetration error NOT included (no valid penetration error map provided).\n")
        f.write("glacier_mass_balance_summary.csv contains the table only; these notes explain its columns.\n")

        f.write("\n")

        f.write("GLACIER-WISE RESULTS\n")
        f.write("-" * 20 + "\n")
        df = result["data"]["df_mass_balance"]

        topo_df = compute_glacier_topo_stats(gui.glacier_path.get(), gui.ref_dem_path.get())
        df = df.merge(topo_df, on="RGI_ID")

        try:
            gdf = gpd.read_file(gui.glacier_path.get())
            with rasterio.open(gui.ref_dem_path.get()) as src:
                dem_crs = src.crs
            gdf = gdf.to_crs(dem_crs)
            gdf["area_km2"] = gdf.geometry.area / 1e6

            use_rgi = "rgi_id" in gdf.columns
            glacier_ids = df["RGI_ID"]
            areas = []

            for i, gid in enumerate(glacier_ids):
                if use_rgi:
                    area = gdf[gdf["rgi_id"] == gid]["area_km2"].values[0]
                else:
                    index = int(gid[1:]) - 1
                    area = gdf.iloc[index]["area_km2"]
                areas.append(area)

            df["Glacier_Area_km2"] = areas

        except Exception as e:
            logging.warning(f"Could not add glacier area: {e}")
            df["Glacier_Area_km2"] = np.nan

        df = df.rename(columns={
            "Elevation_Change": "Elevation_Change_m",
            "Uncertainty": "Elevation_Change_Uncertainty_m",
            "Mass_Balance": "Mass_Balance_mwe_per_yr",
            "MB_Uncertainty": "MB_Uncertainty_Total_mwe_per_yr",
            "MB_Unc_Topographic": "MB_Unc_Topographic_mwe_per_yr",
            "MB_Unc_Density": "MB_Unc_Density_mwe_per_yr",
            "MB_Unc_Penetration": "MB_Unc_SRTM_Penetration_mwe_per_yr",
            "Penetration_Uncertainty_m": "SRTM_Penetration_Error_m",
        })
        first_cols = [
            "RGI_ID", "Elevation_Change_m", "Elevation_Change_Uncertainty_m", "SRTM_Penetration_Error_m",
            "Mass_Balance_mwe_per_yr", "MB_Uncertainty_Total_mwe_per_yr",
            "MB_Unc_Topographic_mwe_per_yr", "MB_Unc_Density_mwe_per_yr", "MB_Unc_SRTM_Penetration_mwe_per_yr",
        ]
        first_cols = [c for c in first_cols if c in df.columns]
        df = df[first_cols + [c for c in df.columns if c not in first_cols]]

        f.write(df.to_string(index=False))

    csv_path = os.path.join(save_dir, "glacier_mass_balance_summary.csv")
    df.to_csv(csv_path, index=False)

    if correction_applied:
        try:
            correction_df = gui.snowfall_estimates_df.copy()
            correction_csv_path = os.path.join(save_dir, "snowfall_correction_values.csv")
            correction_df.to_csv(correction_csv_path, index=False)
        except Exception as e:
            logging.warning(f"Could not save snowfall correction values: {e}")
    raster_map = {
        "dh_after_coreg.tif": result["data"].get("dh_after_coreg"),
        "dh_after_coreg_nmad.tif": result["data"].get("dh_after_coreg_nmad"),
        "dh_after_coreg_nmad_glacierfilter.tif": result["data"].get("dh_after_coreg_nmad_glacierfilter"),
        "dh_interpolated.tif": result["data"].get("dh_interpolated"),
        "sig_dh.tif": result["data"].get("sig_dh"),
        "z_dh.tif": result["data"].get("z_dh"),
    }

    for filename, array in raster_map.items():
        try:
            if array is not None:
                save_raster(array.data, gui.ref_dem_path.get(), os.path.join(save_dir, filename))
        except Exception as e:
            logging.warning(f"Could not save raster '{filename}': {e}")
    plot_map = {
        "Raw DEM Difference": lambda: _plot_raw_dem_difference(gui),
        "Reference DEM with Glacier Shapefile": lambda: gui_plots.display_image(None, gui.ref_dem_path.get(), gui.glacier_path.get(), title="Reference DEM with Glaciers", return_fig=True),
        "To-be-aligned DEM with Glacier Shapefile": lambda: gui_plots.display_image(None, gui.align_dem_path.get(), gui.glacier_path.get(), title="To-be-aligned DEM with Glaciers", return_fig=True),
        "Co-registered DEM Difference": lambda: gui_plots.plot_dh_coreg(None, result["data"]["dh_after_coreg"], gui.glacier_path.get(), "Co-registered DEM Difference", return_fig=True),
        "Filtered DEM Difference (NMAD Outlier Removal)": lambda: gui_plots.plot_dh_coreg(None, result["data"]["dh_after_coreg_nmad"], gui.glacier_path.get(), "Filtered DEM Difference (NMAD Outlier Removal)", return_fig=True),
        "Filtered DEM Difference (NMAD + Absolute Glacier Threshold)": lambda: gui_plots.plot_dh_coreg(None, result["data"]["dh_after_coreg_nmad_glacierfilter"], gui.glacier_path.get(), "Filtered DEM Difference (NMAD + Absolute Glacier Threshold)", return_fig=True),
        "Interpolated DEM Difference (Hypsometric Method)": lambda: gui_plots.plot_dh_coreg(None, result["data"]["dh_interpolated"], gui.glacier_path.get(), "Interpolated DEM Difference (Hypsometric Method)", return_fig=True),
        "Histogram of Interpolated DEM Difference (Glacier Only)": lambda: gui_plots.plot_histogram_interpolated_ddem_glacieronly(None, result["data"]["dh_interpolated"], gui.glacier_path.get(), gui.interpolation_dropdown.get(), return_fig=True),
        "Modelled Error Map (Topographic Uncertainty)": lambda: gui_plots.plot_dh_coreg(None, result["data"]["sig_dh"], gui.glacier_path.get(), "Modelled Error Map (Topographic Uncertainty)", return_fig=True,
                                                                                       cbar_label="Modelled error σ_dh (m)", symmetric=False),
        "Standardized Elevation Changes for Stable Terrain": lambda: gui_plots.plot_dh_coreg(None, result["data"]["z_dh"], gui.glacier_path.get(), "Standardized Elevation Changes for Stable Terrain", return_fig=True,
                                                                                            cbar_label="Standardized dh, z (no unit)"),
        "Empirical and Modelled Variogram": lambda: gui_plots.plot_variogram(None, result["data"]["df_vgm"], result["data"]["func_sum_vgm"], return_fig=True,
                                                                          model_names=result["data"].get("spatial_models")),
        "Glacier-wise Elevation Change and Uncertainty": lambda: gui_plots.plot_glacier_uncertainty(None, result["data"]["df_uncertainty"], return_fig=True),
        "Annual Glacier Mass Balance with Uncertainty": lambda: gui_plots.plot_mass_balance_with_uncertainty(None, result["data"]["df_mass_balance"], "Annual Glacier Mass Balance with Uncertainty", return_fig=True)
    }

    for name, plot_func in plot_map.items():
        try:
            fig = plot_func()
            save_figure(fig, os.path.join(save_dir, clean_filename(name)))
        except Exception as e:
            logging.warning(f"Could not save plot for '{name}': {e}")
def _plot_raw_dem_difference(gui):
    with rio_open(gui.ref_dem_path.get()) as ref, rio_open(gui.align_dem_path.get()) as align:
        ref_data = ref.read(1).astype(float)
        align_data = align.read(1).astype(float)
        ref_data[ref_data == ref.nodata] = np.nan
        align_data[align_data == align.nodata] = np.nan
        dh = align_data - ref_data
        extent = [ref.bounds.left, ref.bounds.right, ref.bounds.bottom, ref.bounds.top]
    gdf = gpd.read_file(gui.glacier_path.get())
    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(dh, cmap='coolwarm', extent=extent, vmin=-300, vmax=300)
    gdf.boundary.plot(ax=ax, edgecolor='black', linewidth=0.5)
    ax.set_title("Raw DEM Difference (Align - Reference)")
    fig.colorbar(im, ax=ax, label='Elevation Difference (m)')
    return fig


def compute_glacier_topo_stats(glacier_path, ref_dem_path):
    ref = DEM(ref_dem_path)
    slope = ref.get_terrain_attribute(attribute=["slope"])
    gdf = gpd.read_file(glacier_path).to_crs(ref.crs)

    use_rgi = "rgi_id" in gdf.columns
    glacier_ids = gdf["rgi_id"].tolist() if use_rgi else [f"G{i+1}" for i in range(len(gdf))]

    topo_stats = []
    for i, geom in enumerate(gdf.geometry):
        single_gdf = gpd.GeoDataFrame(geometry=[geom], crs=gdf.crs)
        mask = Vector(single_gdf).create_mask(ref).data
        elev = ref.data[mask]
        slp = slope[mask]

        topo_stats.append({
            "RGI_ID": glacier_ids[i],
            "Median_Elev": np.nanmedian(elev),
            "Mean_Elev": np.nanmean(elev),
            "Max_Elev": np.nanmax(elev),
            "Min_Elev": np.nanmin(elev),
            "Mean_Slope": np.nanmean(slp),
        })

    return pd.DataFrame(topo_stats)
