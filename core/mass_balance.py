"""Glacier-wise geodetic mass balance and its uncertainty."""

import logging
import numpy as np


def compute_geodetic_mass_balance(
    df_uncertainty,
    ref_date,
    align_date,
    ice_density_uniform,
    ice_density_uncertainty,
    integer_years,
    snowfall_estimates_df=None
):
    no_of_years = (align_date - ref_date).days / 365.25
    if no_of_years <= 0:
        raise ValueError(f"To-be-aligned DEM date ({align_date}) must be after the Reference DEM date ({ref_date}).")
    if snowfall_estimates_df is not None:
        try:
            n_int = float(integer_years)
        except (TypeError, ValueError):
            n_int = None
        if n_int is None or n_int < 1 or n_int != int(n_int):
            raise ValueError(f"'Integer Number of Years' must be a whole number of at least 1 (got '{integer_years}').")

    density = float(ice_density_uniform)
    density_unc = float(ice_density_uncertainty)

    if "Penetration_Uncertainty_m" not in df_uncertainty.columns:
        df_uncertainty["Penetration_Uncertainty_m"] = 0.0
    penetration_m = df_uncertainty["Penetration_Uncertainty_m"].fillna(0.0)

    df_uncertainty["cumulative_Mass_Balance"] = (df_uncertainty["Elevation_Change"] * (density / 1000))

    cum_unc_topo = df_uncertainty["Uncertainty"] * density / 1000
    cum_unc_density = (df_uncertainty["Elevation_Change"] * density_unc / 1000).abs()
    cum_unc_penetration = penetration_m * density / 1000
    df_uncertainty["cumulative_MB_Uncertainty"] = np.sqrt(
        cum_unc_topo**2 + cum_unc_density**2 + cum_unc_penetration**2
    )

    if snowfall_estimates_df is not None:
        try:
            if "Snow Density (kg/m3)" in snowfall_estimates_df.columns:
                snow_density = snowfall_estimates_df["Snow Density (kg/m3)"].astype(float)
            else:
                snow_density = density
                logging.warning("No snow density in snow table; snow corrections applied as pure w.e. (factor 1).")
            f = density / snow_density
            df_uncertainty["cumulative_Mass_Balance"] = (
                df_uncertainty["cumulative_Mass_Balance"]
                + f * (snowfall_estimates_df["Seasonality Correction"]
                       - snowfall_estimates_df["Snow Bias Correction"])
            )
            logging.info(f"Snow corrections applied: snow density {np.unique(snow_density)} kg/m³, "
                         f"factor {np.unique(np.round(f, 3))}")
        except Exception as e:
            raise ValueError(f"Snow corrections could not be applied: {e}") from e

    years = no_of_years if snowfall_estimates_df is None else float(integer_years)

    df_uncertainty["Mass_Balance"] = df_uncertainty["cumulative_Mass_Balance"] / years
    df_uncertainty["MB_Uncertainty"] = df_uncertainty["cumulative_MB_Uncertainty"] / years
    df_uncertainty["MB_Unc_Topographic"] = cum_unc_topo / years
    df_uncertainty["MB_Unc_Density"] = cum_unc_density / years
    df_uncertainty["MB_Unc_Penetration"] = cum_unc_penetration / years

    return df_uncertainty
