from tkinter import Toplevel, Label, Button, messagebox, Frame, LEFT, Entry, Canvas, Scrollbar, filedialog
from tkcalendar import DateEntry
import datetime
import os
import glob
import logging
import geopandas as gpd
import xarray as xr
import pandas as pd
import numpy as np


def open_snow_season_dialog(gui):
    def submit_dates():
        gui.snow_season_inputs = {
            "ref_snow_start": ref_snow_start.get_date(),
            "ref_snow_end": ref_snow_end.get_date(),
            "align_snow_start": align_snow_start.get_date(),
            "align_snow_end": align_snow_end.get_date(),
            "season_start": season_start.get_date(),
            "season_end": season_end.get_date()
        }

        try:
            snow_density = float(snow_density_entry.get())
            if snow_density <= 0:
                raise ValueError
        except ValueError:
            messagebox.showerror("Invalid Input", "Snow density must be a positive number (kg/m³).")
            return

        try:
            glacier_path = gui.glacier_path.get()
            snowfall_df = estimate_snowfall_for_all_glaciers(
                glacier_path,
                gui.snow_season_inputs,
                data_dir="data/era5land_snowfall"
            )
            snowfall_df["Snow Density (kg/m3)"] = snow_density
            gui.snowfall_estimates_df = snowfall_df.copy()
            show_snowfall_estimates_window(gui, snowfall_df)
        except Exception as e:
            messagebox.showerror("Error", f"Snowfall estimation failed:\n{e}")
            return

        dialog.destroy()

    dialog = Toplevel(gui.master)
    dialog.title("Snow Bias Correction & Seasonality Correction Dates")
    screen_h = dialog.winfo_screenheight()
    dialog.geometry(f"800x{int(screen_h * 0.75)}")
    dialog.grab_set()
    dialog.resizable(True, True)

    canvas = Canvas(dialog)
    vscroll = Scrollbar(dialog, orient="vertical", command=canvas.yview)
    canvas.configure(yscrollcommand=vscroll.set)

    scrollable_frame = Frame(canvas)

    def _on_frame_configure(event):
        canvas.configure(scrollregion=canvas.bbox("all"))
    scrollable_frame.bind("<Configure>", _on_frame_configure)

    canvas.create_window((0, 0), window=scrollable_frame, anchor="nw")
    canvas.pack(side="left", fill="both", expand=True)
    vscroll.pack(side="right", fill="y")

    def create_labeled_entry(parent, label_text, default_date):
        row = Frame(parent)
        row.pack(anchor="w", pady=5, padx=15)
        Label(row, text=label_text, width=45, anchor="w").pack(side=LEFT)
        entry = DateEntry(row, date_pattern='dd/mm/yyyy')
        entry.set_date(default_date)
        entry.pack(side=LEFT)
        return entry

    REF_SNOW_YEAR = 1999

    align_dem_date = gui.align_date.get_date()
    ref_dem_date = gui.ref_date.get_date()

    def _with_year(d, year):
        try:
            return d.replace(year=year)
        except ValueError:
            return d.replace(year=year, day=28)

    default_ref_snow_start = datetime.date(REF_SNOW_YEAR, 10, 1)
    default_ref_snow_end = _with_year(align_dem_date, REF_SNOW_YEAR)
    default_align_snow_start = datetime.date(align_dem_date.year, 10, 1)
    default_align_snow_end = align_dem_date
    default_season_start = default_ref_snow_end + datetime.timedelta(days=1)
    default_season_end = ref_dem_date

    ref_snow_start = create_labeled_entry(scrollable_frame, "Reference DEM Snow Bias Start Date:", default_ref_snow_start)
    ref_snow_end = create_labeled_entry(scrollable_frame, "Reference DEM Snow Bias End Date:", default_ref_snow_end)
    align_snow_start = create_labeled_entry(scrollable_frame, "Aligned DEM Snow Bias Start Date:", default_align_snow_start)
    align_snow_end = create_labeled_entry(scrollable_frame, "Aligned DEM Snow Bias End Date:", default_align_snow_end)
    season_start = create_labeled_entry(scrollable_frame, "Seasonality Correction Start Date (Ref DEM):", default_season_start)
    season_end = create_labeled_entry(scrollable_frame, "Seasonality Correction End Date (Ref DEM):", default_season_end)

    # Note for DEMs acquired in late summer, before 1 October
    Label(scrollable_frame, justify=LEFT, wraplength=720, fg="darkred",
          text="Note: if the to-be-aligned DEM is from late summer (August-September), before 1 October:\n"
               "1. Change only the Seasonality Correction Start Date, to 1 October before the reference DEM date "
               "(01/10/1999 for SRTM).\n"
               "2. Leave the four snow bias dates as they are. Their end is before their start, so they give zero.\n"
               "3. Integer Number of Years (main window) must count up to 1 October of the to-be-aligned DEM's year, "
               "e.g. 25 for SRTM and August 2024. Set it before opening this window.\n"
               "This assumes negligible melt and snowfall between the DEM date and 30 September."
          ).pack(anchor="w", padx=15, pady=5)

    density_row = Frame(scrollable_frame)
    density_row.pack(anchor="w", pady=5, padx=15)
    Label(density_row, text="Snow Density on DEM Surfaces (kg/m³):", width=45, anchor="w").pack(side=LEFT)
    snow_density_entry = Entry(density_row, width=12)
    snow_density_entry.insert(0, "300")
    snow_density_entry.pack(side=LEFT)

    button_frame = Frame(dialog)
    button_frame.pack(side="bottom", fill="x", padx=15, pady=10)
    Button(button_frame, text="Submit", command=submit_dates).pack(side="left")
    Button(button_frame, text="Cancel", command=dialog.destroy).pack(side="left", padx=(8, 0))

    def _on_mousewheel(event):
        canvas.yview_scroll(-1 * int(event.delta / 120), "units")
    canvas.bind_all("<MouseWheel>", _on_mousewheel)
    canvas.bind_all("<Button-4>", lambda e: canvas.yview_scroll(-1, "units"))
    canvas.bind_all("<Button-5>", lambda e: canvas.yview_scroll(1, "units"))

    _show_verify_dates_popup(dialog)


def _show_verify_dates_popup(parent, seconds=30):
    popup = Toplevel(parent)
    popup.title("Please verify the dates")
    popup.transient(parent)
    popup.resizable(False, False)
    Label(popup, justify=LEFT, wraplength=420, padx=15, pady=10,
          text="Please verify all snow bias and seasonality dates before pressing Submit.\n\n"
               "The pre-filled dates assume the reference DEM snow year is 1999 (SRTM) and that the "
               "glaciological year starts on 1 October of the to-be-aligned DEM's year.").pack()
    Button(popup, text="Close", command=popup.destroy).pack(pady=(0, 10))
    popup.update_idletasks()
    x = parent.winfo_rootx() + (parent.winfo_width() - popup.winfo_width()) // 2
    y = parent.winfo_rooty() + 80
    popup.geometry(f"+{max(x, 0)}+{max(y, 0)}")
    popup.lift()
    popup.after(seconds * 1000, lambda: popup.winfo_exists() and popup.destroy())
    return popup


def estimate_snowfall_for_all_glaciers(glacier_path, inputs, data_dir="data/era5land_snowfall"):
    gdf = gpd.read_file(glacier_path).to_crs("EPSG:4326")
    use_rgi = "rgi_id" in gdf.columns
    glacier_ids = gdf["rgi_id"].tolist() if use_rgi else [f"{i+1}" for i in range(len(gdf))]

    snowfall_ref, snowfall_align, snowfall_season = [], [], []

    for idx, row in gdf.iterrows():
        geom = row.geometry
        lon, lat = geom.centroid.x, geom.centroid.y

        def sum_snowfall_for_period(start_date, end_date):
            needed_years = set(range(start_date.year, end_date.year + 1))
            if (end_date.month, end_date.day) == (12, 31):
                needed_years.add(end_date.year + 1)

            frames = []
            for grib_path in sorted(glob.glob(os.path.join(data_dir, "*.grib"))):
                try:
                    year = int(os.path.basename(grib_path).split("_")[-1].split(".")[0])
                    if year not in needed_years:
                        continue
                    daily = _daily_snowfall_from_file(grib_path, start_date, end_date, lat, lon)
                    if daily is not None and not daily.empty:
                        frames.append(daily)
                except Exception as e:
                    logging.warning(f"Skipping {grib_path}: {e}")

            if not frames:
                logging.warning(f"No ERA5-Land snowfall found for ({lat:.4f}, {lon:.4f}) "
                                f"between {start_date} and {end_date}; using 0.")
                return 0.0

            daily = _combine_daily_snowfall(frames)
            daily = daily.loc[pd.Timestamp(start_date):pd.Timestamp(end_date)]
            _warn_snowfall_coverage(daily, start_date, end_date, lat, lon)
            return float(daily["sf_m"].clip(lower=0).sum())

        snowfall_ref.append(sum_snowfall_for_period(inputs["ref_snow_start"], inputs["ref_snow_end"]))
        snowfall_align.append(sum_snowfall_for_period(inputs["align_snow_start"], inputs["align_snow_end"]))
        snowfall_season.append(sum_snowfall_for_period(inputs["season_start"], inputs["season_end"]))

    df = pd.DataFrame({
        "Glacier": glacier_ids,
        "Snow Bias Reference DEM": snowfall_ref,
        "Snow Bias Aligned DEM": snowfall_align,
        "Seasonality Correction": snowfall_season,
    })
    df["Snow Bias Correction"] = df["Snow Bias Aligned DEM"] - df["Snow Bias Reference DEM"]
    return df


def _find_era5_cell(sf, lat_pt, lon_pt):
    lats = sf.latitude.values
    lons = sf.longitude.values

    if lats.ndim > 1:
        lats = lats[:, 0]
    if lons.ndim > 1:
        lons = lons[0, :]

    lat_res = abs(lats[0] - lats[1])
    lon_res = abs(lons[1] - lons[0])

    lat_idx = np.where((lats - lat_res/2 <= lat_pt) & (lat_pt < lats + lat_res/2))[0]
    lon_idx = np.where((lons - lon_res/2 <= lon_pt) & (lon_pt < lons + lon_res/2))[0]

    if len(lat_idx) == 0 or len(lon_idx) == 0:
        return None
    return lats[lat_idx[0]], lons[lon_idx[0]]


def _daily_snowfall_from_file(grib_file, start_date, end_date, lat_pt, lon_pt):
    ds = xr.open_dataset(grib_file, engine="cfgrib")
    if "sf" not in ds:
        raise ValueError(f"'sf' variable not found in {grib_file}")

    sf = ds["sf"].sel(time=slice(str(start_date), str(end_date)))
    if sf.sizes.get("time", 0) == 0:
        return pd.DataFrame(columns=["sf_m", "hours"], dtype=float)

    cell = _find_era5_cell(sf, lat_pt, lon_pt)
    if cell is None:
        logging.warning(f"Centroid ({lat_pt:.4f}, {lon_pt:.4f}) falls outside ERA5 grid extent in {grib_file}")
        return None
    cell_lat, cell_lon = cell

    sf_cell = sf.sel(latitude=cell_lat, longitude=cell_lon)
    if "step" not in sf_cell.dims:
        sf_cell = sf_cell.expand_dims("step", axis=-1)
    sf_cell = sf_cell.transpose("time", "step")

    vals = sf_cell.values.astype(float)
    hours = sf_cell["step"].values / np.timedelta64(1, "h")

    valid = ~np.isnan(vals)
    has_data = valid.any(axis=1)
    last = vals.shape[1] - 1 - np.argmax(valid[:, ::-1], axis=1)
    rows = np.arange(vals.shape[0])

    daily = pd.DataFrame(
        {"sf_m": vals[rows, last], "hours": hours[last]},
        index=pd.DatetimeIndex(sf_cell["time"].values).normalize(),
    )
    return daily[has_data]


def _combine_daily_snowfall(frames):
    daily = pd.concat(frames)
    daily = daily.sort_values("hours", kind="stable")
    return daily.groupby(level=0).last().sort_index()


def _warn_snowfall_coverage(daily, start_date, end_date, lat_pt, lon_pt):
    expected = pd.date_range(pd.Timestamp(start_date), pd.Timestamp(end_date), freq="D")
    missing = expected.difference(daily.index)
    partial = daily.index[daily["hours"] < 24]
    if len(missing):
        logging.warning(f"({lat_pt:.4f}, {lon_pt:.4f}): {len(missing)} day(s) between {start_date} and "
                        f"{end_date} have no ERA5-Land snowfall (first: {missing[0].date()}). Is a yearly file missing?")
    if len(partial):
        logging.warning(f"({lat_pt:.4f}, {lon_pt:.4f}): end-of-day (24 h) snowfall unavailable for "
                        f"{', '.join(str(d.date()) for d in partial[:5])}{' ...' if len(partial) > 5 else ''}; "
                        f"used the last available hour instead (next year's file needed for 31 Dec).")


def show_snowfall_estimates_window(gui, df):
    window = Toplevel(gui.master)
    window.title("Snowfall Estimates")
    window.geometry("1000x600")
    window.grab_set()
    window.resizable(True, True)

    container = Frame(window)
    container.pack(fill="both", expand=True)

    canvas = Canvas(container)
    vscroll = Scrollbar(container, orient="vertical", command=canvas.yview)
    hscroll = Scrollbar(container, orient="horizontal", command=canvas.xview)
    canvas.configure(yscrollcommand=vscroll.set, xscrollcommand=hscroll.set)

    vscroll.pack(side="right", fill="y")
    hscroll.pack(side="bottom", fill="x")
    canvas.pack(side="left", fill="both", expand=True)

    inner = Frame(canvas)
    canvas.create_window((0, 0), window=inner, anchor="nw")

    def _on_frame_configure(event):
        canvas.configure(scrollregion=canvas.bbox("all"))
    inner.bind("<Configure>", _on_frame_configure)

    headers = list(df.columns)
    for j, header in enumerate(["Glacier"] + headers[1:]):
        Label(inner, text=header, font=("Arial", 10, "bold"), width=20).grid(row=0, column=j, padx=5, pady=5)

    for i, row in df.iterrows():
        Label(inner, text=row["Glacier"], width=20).grid(row=i + 1, column=0, padx=5)
        for j, col in enumerate(headers[1:], start=1):
            Label(inner, text=f"{row[col]:.4f}", width=20, relief="sunken", anchor="e").grid(
                row=i + 1, column=j, padx=3, pady=1)

    def save_and_close():
        window.destroy()

        try:
            if hasattr(gui, "result") and gui.result and "df_uncertainty" in gui.result["data"]:
                from core.mass_balance import compute_geodetic_mass_balance
                df_uncertainty = gui.result["data"]["df_uncertainty"]
                updated_df = compute_geodetic_mass_balance(
                    df_uncertainty=df_uncertainty,
                    ref_date=gui.ref_date.get_date(),
                    align_date=gui.align_date.get_date(),
                    ice_density_uniform=gui.param_vars[2].get(),
                    ice_density_uncertainty=gui.param_vars[3].get(),
                    integer_years=gui.param_vars[4].get(),
                    snowfall_estimates_df=gui.snowfall_estimates_df
                )
                gui.result["data"]["df_mass_balance"] = updated_df
                gui.plot_options.set("Annual Glacier Mass Balance with Uncertainty")
                gui.update_plot()

                if messagebox.askyesno(
                    "Save Updated Report",
                    "Mass balance has been updated with the snow corrections.\nWould you like to save all plots and generate the updated report?"
                ):
                    from core.report_and_plots import save_all_figures_and_report
                    save_dir = filedialog.askdirectory(title="Select folder to save report and plots")
                    if save_dir:
                        save_all_figures_and_report(gui.result, gui, save_dir)

        except Exception as e:
            messagebox.showerror("Mass balance not updated", f"Could not update the mass balance:\n{e}")

    bottom_frame = Frame(window)
    bottom_frame.pack(side="bottom", fill="x", pady=10)
    Button(bottom_frame, text="Apply to Mass Balance & Close", command=save_and_close, bg="lightblue").pack(pady=5)

    def _on_mousewheel(event):
        canvas.yview_scroll(-1 * int(event.delta / 120), "units")
    canvas.bind_all("<MouseWheel>", _on_mousewheel)
    canvas.bind_all("<Button-4>", lambda e: canvas.yview_scroll(-1, "units"))
    canvas.bind_all("<Button-5>", lambda e: canvas.yview_scroll(1, "units"))

