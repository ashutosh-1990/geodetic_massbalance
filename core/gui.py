"""Main Tkinter window of the Geodetic Glacier Mass Balance Tool."""

import os
import sys
import platform
import subprocess
import warnings
import datetime
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
import numpy as np
import geopandas as gpd
import rasterio
from rasterio import features
from rasterio import open as rio_open
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import xdem
from tkcalendar import DateEntry
from PIL import Image, ImageTk
from core import gui_plots
from core.main_controller import run_geodetic_pipeline
from core.corrections import open_snow_season_dialog
from core.report_and_plots import save_all_figures_and_report


def restart_gui():
    root = tk.Tk()
    root.withdraw()
    confirm = messagebox.askyesno("Confirm Restart", "Are you sure you want to close and restart the application?")
    root.destroy()

    if confirm:
        try:
            script_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "run_gui.py"))
            subprocess.Popen([sys.executable, script_path], close_fds=True)
        except Exception as e:
            messagebox.showerror("Restart Failed", f"Could not restart GUI:\n{e}")
            return

        os._exit(0)


LOCAL_HYPSOMETRIC_UNAVAILABLE = "local_hypsometric - Not available now (future version)"


class Geodetic_MB_GUI:
    def __init__(self, master):
        self.master = master
        self.master.title("Geodetic Glacier Mass Balance Tool")
        self.master.state('zoomed')
        self.pane = tk.PanedWindow(master, orient=tk.HORIZONTAL, sashrelief=tk.RAISED)
        self.pane.pack(fill=tk.BOTH, expand=True)

        self.center_progress_frame = tk.Frame(master)
        self.center_progress_frame.place(relx=0.5, rely=0.5, anchor=tk.CENTER)
        self.center_progress_label = tk.Label(self.center_progress_frame, text="Running model...", fg="blue", font=("Helvetica", 14, "italic"))
        self.center_progress_label.pack()
        self.center_progress_bar = ttk.Progressbar(self.center_progress_frame, mode="determinate", length=500)
        self.center_progress_bar.pack(pady=10)
        self.center_progress_frame.place_forget()

        self.left_frame = tk.Frame(self.pane, width=980)
        self.right_frame = tk.Frame(self.pane)
        self.pane.add(self.left_frame, minsize=900)
        self.pane.add(self.right_frame)
        self.result = None
        self.input_entries = {}
        self.build_left_pane()
        self.build_right_pane()

    def update_progress(self, percent, message=""):
        self.center_progress_bar["value"] = percent
        if message:
            self.center_progress_label.config(text=message)
        self.master.update_idletasks()

    def add_placeholder(self, entry, placeholder):
        get_placeholder = placeholder if callable(placeholder) else (lambda: placeholder)
        entry.insert(0, get_placeholder())
        entry.config(fg="gray")
        def on_focus_in(event):
            if entry.get() == get_placeholder():
                entry.delete(0, tk.END)
                entry.config(fg="black")
        def on_focus_out(event):
            if not entry.get():
                entry.insert(0, get_placeholder())
                entry.config(fg="gray")
        entry.bind("<FocusIn>", on_focus_in)
        entry.bind("<FocusOut>", on_focus_out)

    def build_left_pane(self):
        row = 0
        top_frame = tk.Frame(self.left_frame)
        top_frame.grid(row=row, column=0, columnspan=3, sticky="w", pady=(5, 10))
        tk.Label(top_frame, text="Geodetic Glacier Mass Balance Tool", font=("Helvetica", 22, "bold")).pack(side=tk.LEFT)
        row += 1
        self.ref_dem_path = tk.StringVar()
        self.align_dem_path = tk.StringVar()
        self.unstable_path = tk.StringVar()
        self.glacier_path = tk.StringVar()
        self.srtm_penetration_path = tk.StringVar()
        self.all_glaciers_path = tk.StringVar()
        self.file_placeholders = {}
        file_inputs = [
            ("Reference DEM (Raster File)", self.ref_dem_path, "Enter the reference DEM file path (Ref. Help, Sec. 5) ", "reference"),
            ("To-be-aligned DEM (Raster File)", self.align_dem_path, "Enter the to-be-aligned DEM file path", "to-be-aligned"),
            ("Unstable Terrain (Shapefile)", self.unstable_path, "Enter the shape file path: all glaciers in tile + other unstable terrain (optional)", "unstable"),
            ("Glaciers (Shapefile)", self.glacier_path, "Enter the glacier shape file path - For Geodetic Mass Balance Assessment (Ref. Help, Section 2)", "glaciers"),
            ("SRTM Penetration Error Map (Raster File)", self.srtm_penetration_path, "Optional: full path to SRTM penetration error map (.tif)", "srtm_penetration"),
            ("All Glaciers in Tile (Shapefile)", self.all_glaciers_path, "Probably same as unstable terrain, unless it contains more than all glaciers", "all_glaciers"),
        ]
        for text, var, placeholder, key in file_inputs:
            self.file_placeholders[key] = placeholder
            tk.Label(self.left_frame, text=text).grid(row=row, column=0, sticky="w", pady=4, padx=(10, 5))
            entry = tk.Entry(self.left_frame, textvariable=var, width=96)
            entry.grid(row=row, column=1, sticky="w")
            self.input_entries[key] = entry
            self.add_placeholder(entry, placeholder)
            def on_key(event, e=entry):
                e.config(fg="blue")
            entry.bind("<KeyRelease>", on_key)
            tk.Button(self.left_frame, text="Browse", command=lambda v=var, k=key: self.browse_file(v, k)).grid(row=row, column=2, sticky="w")
            row += 1

        self._all_glaciers_autofilled = ""
        self.unstable_path.trace_add("write", self._sync_all_glaciers_from_unstable)

        tk.Label(self.left_frame, text="Reference DEM Date").grid(row=row, column=0, sticky="w", pady=4, padx=(10, 5))
        self.ref_date = DateEntry(self.left_frame, date_pattern='dd/mm/yyyy', year=2000, month=2, day=22,
                                  mindate=datetime.date(1970, 1, 1), maxdate=datetime.date(2100, 12, 31))
        self.ref_date.grid(row=row, column=1, sticky="w")
        row += 1

        tk.Label(self.left_frame, text="To-be-aligned DEM Date").grid(row=row, column=0, sticky="w", pady=4, padx=(10, 5))
        self.align_date = DateEntry(self.left_frame, date_pattern='dd/mm/yyyy', year=2014,
                                    mindate=datetime.date(1970, 1, 1), maxdate=datetime.date(2100, 12, 31))
        self.align_date.grid(row=row, column=1, sticky="w")
        row += 1

        tk.Label(self.left_frame, text="Co-registration Pipeline").grid(row=row, column=0, sticky="w", pady=4, padx=(10, 5))
        self.coreg_algo = ttk.Combobox(self.left_frame, values=[
            "Nuth & Kaab (NK)",
            "NK + Deramp (polynomial order = 1)",
            "VS + ICP + NK",
        ], state="readonly", width=42)
        self.coreg_algo.set("Nuth & Kaab (NK)")
        self.coreg_algo.grid(row=row, column=1, columnspan=2, sticky="w")
        row += 1

        entries = [
            ("NMAD Filtering", "6"),
            ("Absolute threshold filter value (meters)", "Glacier surface dh filter (Ref. Help, Section 7)"),
            ("Ice Density (Uniform, Kg/m3)", "850"),
            ("Ice Density Uncertainty (Kg/m3)", "60"),
            ("Integer Number of Years", lambda: self._years_default),
        ]

        self._years_default = self._compute_default_years()
        self.param_vars = []
        self.param_entries = []
        for text, default in entries:
            var = tk.StringVar()
            self.param_vars.append(var)
            tk.Label(self.left_frame, text=text).grid(row=row, column=0, sticky="w", pady=4, padx=(10, 5))
            entry = tk.Entry(self.left_frame, textvariable=var, width=45)
            entry.grid(row=row, column=1, columnspan=2, sticky="w")
            self.param_entries.append(entry)
            self.add_placeholder(entry, default)
            row += 1

        for date_widget in (self.ref_date, self.align_date):
            date_widget.bind("<<DateEntrySelected>>", self._update_years_default, add="+")
            date_widget.bind("<FocusOut>", self._update_years_default, add="+")

        tk.Label(self.left_frame, text="Elevation Heteroscedasticity").grid(row=row, column=0, sticky="w", pady=4, padx=(10, 5))
        self.hetero_dropdown = ttk.Combobox(self.left_frame, values=[
            "slope",
            "aspect",
            "curvature",
            "slope, aspect",
            "slope, curvature",
            "aspect, curvature",
            "slope, aspect, curvature"
        ], state="readonly", width=42)
        self.hetero_dropdown.set("slope, aspect")
        self.hetero_dropdown.grid(row=row, column=1, columnspan=2, sticky="w")
        row += 1

        tk.Label(self.left_frame, text="Spatial Correlations").grid(row=row, column=0, sticky="w", pady=4, padx=(10, 5))
        self.spatial_corr_dropdown = ttk.Combobox(self.left_frame, values=[
            "Gaussian, Spherical"
        ], state="readonly", width=42)
        self.spatial_corr_dropdown.set("Gaussian, Spherical")
        self.spatial_corr_dropdown.grid(row=row, column=1, columnspan=2, sticky="w")
        row += 1

        tk.Label(self.left_frame, text="Interpolation Algorithm").grid(row=row, column=0, sticky="w", pady=4, padx=(10, 5))
        self.interpolation_dropdown = ttk.Combobox(self.left_frame, values=[
            "regional_hypsometric, absolute threshold filter",
            LOCAL_HYPSOMETRIC_UNAVAILABLE,
        ], state="readonly", width=60)
        self.interpolation_dropdown.set("regional_hypsometric, absolute threshold filter")
        self.interpolation_dropdown.grid(row=row, column=1, columnspan=2, sticky="w")
        self.interpolation_dropdown.bind("<<ComboboxSelected>>", self._on_interpolation_selected)
        row += 1

        button_frame = tk.Frame(self.left_frame)
        button_frame.grid(row=row, column=0, columnspan=3, pady=(10, 5), sticky="w")
        tk.Button(button_frame, text="RUN MODEL", width=15, command=self.run_model).pack(side=tk.LEFT, padx=5)
        tk.Button(button_frame, text="Help", width=18, command=self.show_info).pack(side=tk.LEFT, padx=5)
        tk.Button(button_frame, text="Case Study", width=15, command=self.load_case_study).pack(side=tk.LEFT, padx=5)
        tk.Button(button_frame, text="DEM Similarity Test", width=20, command=self.dem_similarity_test).pack(side=tk.LEFT, padx=5)
        tk.Button(button_frame, text="LICENSE", width=12, command=self.show_license).pack(side=tk.LEFT, padx=5)

        row += 1
        button_row = tk.Frame(self.left_frame)
        button_row.grid(row=row, column=0, columnspan=3, sticky="w", padx=10, pady=(0, 10))
        tk.Button(button_row, text="View Log File", width=14, command=self.open_log_file).pack(side=tk.LEFT, padx=(0, 10))

        def open_correction_dialog_if_ready():
            if hasattr(self, "result") and self.result and self.result.get("data"):
                open_snow_season_dialog(self)
            else:
                messagebox.showwarning("Run Model First", "Please run the model at least once before applying snowfall correction.")

        self.snow_correction_button = tk.Button(
            button_row,
            text="Snow Bias Correction & Seasonality Correction",
            command=open_correction_dialog_if_ready,
            state="disabled"
        )
        self.snow_correction_button.pack(side=tk.LEFT)

        tk.Button(button_row,text="Close & Restart",command=restart_gui,width=16).pack(side=tk.LEFT, padx=(10, 0))

    def build_right_pane(self):
        dropdown_frame = tk.Frame(self.right_frame)
        dropdown_frame.pack(fill="x", pady=(10, 5))

        tk.Label(dropdown_frame, text="Select View:").pack(side=tk.LEFT, padx=(10, 5))
        self.plot_options = ttk.Combobox(dropdown_frame, values=[
            "Welcome Image",
            "Reference DEM with Glacier Shapefile",
            "To-be-aligned DEM with Glacier Shapefile",
            "Raw DEM Difference",
            "Co-registered DEM Difference",
            "Filtered DEM Difference (NMAD Outlier Removal)",
            "Histogram Plot (NMAD Filtered DEM Difference)",
            "Histogram Plot (NMAD Filtered over Glacier Surface)",
            "Filtered DEM Difference (NMAD + Absolute Glacier Threshold)",
            "Histogram Plot (Absolute Glacier Threshold - Glacier Surface)",
            "Hypsometric Plot (Absolute Glacier Threshold)",
            "Interpolated DEM Difference (Hypsometric Method)",
            "Histogram of Interpolated DEM Difference (Glacier Only)",
            "Histogram of Interpolated DEM Difference (Stable Terrain Only)",
            "Visualize Elevation Heteroscedasticity (SLOPE)",
            "Visualize Elevation Heteroscedasticity (ASPECT)",
            "Visualize Elevation Heteroscedasticity (CURVATURE)",
            "Visualize Elevation Heteroscedasticity (SLOPE, ASPECT)",
            "Visualize Elevation Heteroscedasticity (SLOPE, CURVATURE)",
            "Visualize Elevation Heteroscedasticity (ASPECT, CURVATURE)",
            "Modelled Error Map (Topographic Uncertainty)",
            "Standardized Elevation Changes for Stable Terrain",
            "Histogram of z_dh for Stable Terrain",
            "Empirical and Modelled Variogram",
            "Glacier-wise Elevation Change and Uncertainty",
            "Annual Glacier Mass Balance with Uncertainty"
        ], state="readonly", width=60)
        self.plot_options.set("Welcome Image")
        self.plot_options.pack(side=tk.LEFT, padx=(0, 10))
        self.plot_options.bind("<<ComboboxSelected>>", self.update_plot)
        self.canvas_frame = tk.Frame(self.right_frame)
        self.canvas_frame.pack(fill="both", expand=True)
        self.master.after(200, self.show_welcome_image)

    def show_welcome_image(self):
        for widget in self.canvas_frame.winfo_children():
            widget.destroy()

        welcome_img_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "assets", "welcome_img.png"))
        if not os.path.exists(welcome_img_path):
            tk.Label(self.canvas_frame, text="Welcome image not found.").pack()
            return

        try:
            img = Image.open(welcome_img_path)
            w, h = self.right_frame.winfo_width(), self.right_frame.winfo_height()
            if w == 1 or h == 1:
                w, h = 700, 600
            max_width = w - 60
            max_height = int((h - 100) * 0.85)
            img.thumbnail((max_width, max_height), Image.Resampling.LANCZOS)
            self._welcome_img_ref = ImageTk.PhotoImage(img)
            label = tk.Label(self.canvas_frame, image=self._welcome_img_ref)
            label.image = self._welcome_img_ref
            label.pack(pady=10, expand=True)
        except Exception as e:
            tk.Label(self.canvas_frame, text=f"Image error: {e}").pack()

    def update_plot(self, event=None):
        plt.close("all")
        selection = self.plot_options.get()

        input_only_views = ("Welcome Image", "Reference DEM with Glacier Shapefile",
                            "To-be-aligned DEM with Glacier Shapefile", "Raw DEM Difference")
        run_ok = isinstance(self.result, dict) and self.result.get("status") == "success" and self.result.get("data")
        if selection not in input_only_views and not run_ok:
            messagebox.showinfo("No results yet", "Please run the model first (successfully) to see this view.")
            return

        if selection == "Welcome Image":
            self.show_welcome_image()

        elif selection == "Reference DEM with Glacier Shapefile":
            gui_plots.display_image(
                self.canvas_frame, self.ref_dem_path.get(), self.glacier_path.get(),
                title="Reference DEM with Glaciers"
            )

        elif selection == "To-be-aligned DEM with Glacier Shapefile":
            gui_plots.display_image(
                self.canvas_frame, self.align_dem_path.get(), self.glacier_path.get(),
                title="To-be-aligned DEM with Glaciers"
            )

        elif selection == "Raw DEM Difference":
            self.plot_raw_dem_difference()

        elif selection == "Co-registered DEM Difference":
            if self.result and self.result.get("data") and "dh_after_coreg" in self.result["data"]:
                gui_plots.plot_dh_coreg2(self.canvas_frame, self.result["data"]["dh_after_coreg"], self.glacier_path.get(),"Co-registered DEM Difference")
            else:
                messagebox.showerror("Error", "No co-registered DEM available. Please check the input and run the model again. Check the logbook for details.")

        elif selection == "Filtered DEM Difference (NMAD Outlier Removal)":
            self.plot_filtered_dem_difference()

        elif selection == "Histogram Plot (NMAD Filtered DEM Difference)":
            self.plot_histogram_filtered_dem()

        elif selection == "Histogram Plot (NMAD Filtered over Glacier Surface)":
            self.plot_histogram_glacier_masked()

        elif selection == "Filtered DEM Difference (NMAD + Absolute Glacier Threshold)":
            if self.result and self.result.get("data") and "dh_after_coreg_nmad_glacierfilter" in self.result["data"]:
                gui_plots.plot_dh_coreg(self.canvas_frame, self.result["data"]["dh_after_coreg_nmad_glacierfilter"], self.glacier_path.get(),"Filtered DEM Difference (NMAD + Absolute Glacier Threshold)")
            else:
                messagebox.showerror("Error", "No filtered DEM available. Please check the input and run the model again. Check the logbook for details.")

        elif selection == "Histogram Plot (Absolute Glacier Threshold - Glacier Surface)":
            self.plot_histogram("dh_after_coreg_nmad_glacierfilter", "Absolute Glacier Threshold", glacier_only=True)

        elif selection == "Hypsometric Plot (Absolute Glacier Threshold)":
            self.plot_hypsometric_curve("dh_after_coreg_nmad_glacierfilter")

        elif selection == "Interpolated DEM Difference (Hypsometric Method)":
            if self.result and self.result.get("data") and "dh_interpolated" in self.result["data"]:
                interp_method = self.interpolation_dropdown.get()
                plot_title = f"dDEM interpolation raster \n({interp_method})"

                gui_plots.plot_dh_coreg(
                    self.canvas_frame,
                    self.result["data"]["dh_interpolated"],
                    self.glacier_path.get(),
                    plot_title=plot_title)
            else:
                messagebox.showerror("Error", "Interpolated DEM not available. Please run the model first.")

        elif selection == "Histogram of Interpolated DEM Difference (Glacier Only)":
            if self.result and "dh_interpolated" in self.result["data"]:
                algo = self.interpolation_dropdown.get()
                gui_plots.plot_histogram_interpolated_ddem_glacieronly(self.canvas_frame, self.result["data"]["dh_interpolated"], self.glacier_path.get(), algo)

        elif selection == "Histogram of Interpolated DEM Difference (Stable Terrain Only)":
            gui_plots.plot_dh_interpolated_histogram(
                self.result["data"]["dh_interpolated"],
                unstable_shp=self.get_path("unstable"),
                canvas_frame=self.canvas_frame
            )

        elif selection.startswith("Visualize Elevation Heteroscedasticity"):
            if not self.result or "dh_interpolated" not in self.result["data"]:
                messagebox.showerror("Error", "Interpolated DEM not available. Please run the model first.")
                return

            ref_dem = self.ref_dem_path.get()
            unstable_path = self.get_path("unstable")
            dh = self.result["data"]["dh_interpolated"]

            if "SLOPE, ASPECT" in selection:
                plot_vars = ["slope", "aspect"]
            elif "SLOPE, CURVATURE" in selection:
                plot_vars = ["slope", "curvature"]
            elif "ASPECT, CURVATURE" in selection:
                plot_vars = ["aspect", "curvature"]
            elif "SLOPE" in selection:
                plot_vars = ["slope"]
            elif "ASPECT" in selection:
                plot_vars = ["aspect"]
            elif "CURVATURE" in selection:
                plot_vars = ["curvature"]
            else:
                plot_vars = []

            gui_plots.plot_elevation_heteroscedasticity(self.canvas_frame, dh, ref_dem, unstable_path, plot_vars)

        elif selection == "Modelled Error Map (Topographic Uncertainty)":
            gui_plots.plot_dh_coreg(self.canvas_frame, self.result["data"]["sig_dh"], self.glacier_path.get(), plot_title="Modelled Error Map (σ_dh)",
                                    cbar_label="Modelled error σ_dh (m)", symmetric=False)

        elif selection == "Standardized Elevation Changes for Stable Terrain":
            gui_plots.plot_dh_coreg(self.canvas_frame, self.result["data"]["z_dh"], self.glacier_path.get(), plot_title="Standardized Elevation Changes (z_dh)",
                                    cbar_label="Standardized dh, z (no unit)")

        elif selection == "Histogram of z_dh for Stable Terrain":
            gui_plots.plot_zdh_histogram(
                self.result["data"]["z_dh"],
                unstable_shp=self.get_path("unstable"),
                canvas_frame=self.canvas_frame,
                z_scale=self.result["data"].get("z_scale"),
            )

        elif selection == "Empirical and Modelled Variogram":
            gui_plots.plot_variogram(
                self.canvas_frame,
                self.result["data"]["df_vgm"],
                self.result["data"]["func_sum_vgm"],
                model_names=self.result["data"].get("spatial_models"),
            )

        elif selection == "Glacier-wise Elevation Change and Uncertainty":
            gui_plots.plot_glacier_uncertainty(self.canvas_frame, self.result["data"]["df_uncertainty"])

        elif selection == "Annual Glacier Mass Balance with Uncertainty":
            plot_title = (
                "GEODETIC GLACIER MASS BALANCE \n"
                f"(Coregistration Algorithm: {self.coreg_algo.get()},\n Interpolation & Filter Algo: {self.interpolation_dropdown.get()},\n "
                f"Ice Density: {self.param_vars[2].get()}, Ice Density Uncertainty: {self.param_vars[3].get()},"
                f"Heteroscedasticity: {self.hetero_dropdown.get()},\n Spatial Correlation: {self.spatial_corr_dropdown.get()})"
            )

            gui_plots.plot_mass_balance_with_uncertainty(
                self.canvas_frame,
                self.result["data"]["df_mass_balance"],
                plot_title
            )

    def browse_file(self, var, key):
        if key == "srtm_penetration":
            file_path = filedialog.askopenfilename(
                title="Select SRTM Penetration Error Map",
                filetypes=[("GeoTIFF", "*.tif *.tiff"), ("All files", "*.*")])
        elif key == "all_glaciers":
            file_path = filedialog.askopenfilename(
                title="Select All Glaciers in Tile Shapefile",
                filetypes=[("Shapefile", "*.shp"), ("All files", "*.*")])
        else:
            file_path = filedialog.askopenfilename()
        if file_path:
            var.set(file_path)
            if key in self.input_entries:
                self.input_entries[key].config(fg="blue")

            if key in ("srtm_penetration", "all_glaciers"):
                return

            if self.ref_dem_path.get() and self.align_dem_path.get():
                self.plot_options.set("Raw DEM Difference")
                self.plot_raw_dem_difference()


    def get_path(self, key):
        var = {
            "reference": self.ref_dem_path,
            "to-be-aligned": self.align_dem_path,
            "unstable": self.unstable_path,
            "glaciers": self.glacier_path,
            "srtm_penetration": self.srtm_penetration_path,
            "all_glaciers": self.all_glaciers_path,
        }[key]
        path = var.get().strip()
        if path == self.file_placeholders.get(key, "").strip():
            return ""
        return path

    def get_srtm_penetration_path(self):
        return self.get_path("srtm_penetration")

    def _compute_default_years(self):
        try:
            return str(self.align_date.get_date().year - self.ref_date.get_date().year + 1)
        except Exception:
            return "15"

    def _update_years_default(self, *args):
        if not hasattr(self, "param_vars") or len(self.param_vars) < 5:
            return
        new_default = self._compute_default_years()
        years_var = self.param_vars[4]
        if years_var.get() in ("", self._years_default):
            years_var.set(new_default)
        self._years_default = new_default

    def _sync_all_glaciers_from_unstable(self, *args):
        all_entry = self.input_entries.get("all_glaciers")
        if all_entry is None:
            return
        all_placeholder = self.file_placeholders.get("all_glaciers", "")
        current = self.all_glaciers_path.get()
        if current not in ("", all_placeholder, self._all_glaciers_autofilled):
            return

        unstable = self.unstable_path.get().strip()
        if unstable in ("", self.file_placeholders.get("unstable", "").strip()):
            self.all_glaciers_path.set(all_placeholder)
            all_entry.config(fg="gray")
            self._all_glaciers_autofilled = ""
            return

        self.all_glaciers_path.set(unstable)
        all_entry.config(fg="blue")
        self._all_glaciers_autofilled = unstable

    def get_all_glaciers_path(self):
        return self.get_path("all_glaciers")

    def _on_interpolation_selected(self, event=None):
        if self.interpolation_dropdown.get() == LOCAL_HYPSOMETRIC_UNAVAILABLE:
            messagebox.showinfo("Not available",
                                "Local hypsometric interpolation is not available in this version.\n"
                                "It will come in a future version.\n\nRegional hypsometric is used.")
            self.interpolation_dropdown.set("regional_hypsometric, absolute threshold filter")

    def run_model(self):
        mandatory = [
            ("reference", "Reference DEM (Raster File)"),
            ("to-be-aligned", "To-be-aligned DEM (Raster File)"),
            ("unstable", "Unstable Terrain (Shapefile)"),
            ("glaciers", "Glaciers (Shapefile)"),
        ]
        missing = [label for key, label in mandatory if not self.get_path(key)]
        if missing:
            messagebox.showwarning("Missing input", "Please select:\n\n" + "\n".join("• " + m for m in missing))
            return
        if self.interpolation_dropdown.get() == LOCAL_HYPSOMETRIC_UNAVAILABLE:
            self._on_interpolation_selected()
            return

        self.center_progress_frame.place(relx=0.5, rely=0.5, anchor=tk.CENTER)
        self.update_progress(10, "Starting model...")

        try:
            interpolation_value = self.interpolation_dropdown.get()
            try:
                interpolation_method, glacier_filter_type = interpolation_value.split(", ")
            except ValueError:
                interpolation_method = interpolation_value
                glacier_filter_type = None

            self.update_progress(20, "Running coregistration...")

            if hasattr(self, "snowfall_estimates_df"):
                del self.snowfall_estimates_df

            self.result = run_geodetic_pipeline(
                ref_dem=self.get_path("reference"),
                align_dem=self.get_path("to-be-aligned"),
                unstable_shp=self.get_path("unstable"),
                glacier_shp=self.get_path("glaciers"),
                srtm_penetration_map=self.get_srtm_penetration_path(),
                all_glaciers_shp=self.get_all_glaciers_path(),
                ref_date=self.ref_date.get_date(),
                align_date=self.align_date.get_date(),
                coreg_algo=self.coreg_algo.get(),
                params=[v.get() for v in self.param_vars],
                heteroscedasticity=self.hetero_dropdown.get(),
                spatial_correlation=self.spatial_corr_dropdown.get(),
                interpolation_algo=interpolation_method,
                glacier_filter_type=glacier_filter_type,
                canvas_frame=self.canvas_frame,
                view_option=self.plot_options.get(),
                progress_callback=self.update_progress,
                snowfall_estimates_df=getattr(self, "snowfall_estimates_df", None),
            )

            self.update_progress(100, "Finalizing...")

            if isinstance(self.result, dict) and self.result.get("status") == "success":
                if hasattr(self, "snow_correction_button"):
                    self.snow_correction_button.config(state="normal", bg="lightgreen")

                messagebox.showinfo("Success", self.result.get("message", "Mass balance estimation complete!"))
                self.plot_options.set("Annual Glacier Mass Balance with Uncertainty")
                self.update_plot()

                if messagebox.askyesno("Save Report", "Do you want to save all figures and generate a report?"):
                    save_dir = filedialog.askdirectory(title="Select directory to save report and images")
                    if save_dir:
                        save_all_figures_and_report(self.result, self, save_dir)

            else:
                messagebox.showerror("Error", f"{self.result.get('message', 'An error occurred.')} \n\nPlease check the log for details.")

        except Exception as e:
            messagebox.showerror("Error", f"A critical error occurred:\n{e}\n\nPlease check the log for more details.")
            self.open_log_file()

        finally:
            self.center_progress_bar["value"] = 0
            self.center_progress_frame.place_forget()

    def show_info(self):
        message = (
            "This GUI tool is used to estimate glacier mass balance using the geodetic method.\n\n"
            "Key Information for end users:\n\n"
            "1. The readme document contains installation instructions.\n\n"
            "2. The glacier shapefile input should contain 'rgi_id' as an attribute.\n\n"
            "3. The modules for co-registration and uncertainty estimation is taken as is from xDEM package (https://xdem.readthedocs.io/en/stable/about_xdem.html).\n\n"
            "4. Research Paper Reference (related to xDEM) - https://ieeexplore.ieee.org/document/9815885/ \n\n"
            "5. In case of DEM generated via microwave data, for e.g., SRTM - snow penetration correction is assumed \n\n"
            "6. For detailed instructions on various parameters - a manual is being developed for step-by-step procedure - will be released in next version \n\n"
            "7. Write an arbitary HIGH default value here, e.g., 10000, if no specific value is chosen for absolute threshold filter \n\n"
            "8. Make sure all files are projected in their appropriate UTM zones \n\n"
            "9. When using the SRTM Penetration Error Map, the Reference DEM must already be penetration-corrected "
            "(e.g., SRTM + penetration map). The tool does not apply the penetration correction itself; it only adds "
            "the penetration error (1-sigma, metres) to the mass balance uncertainty \n\n"
        )
        messagebox.showinfo("Help", message)

    def load_case_study(self):
        base_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "test"))
        self.ref_dem_path.set(os.path.join(base_path, "SRTM_3142026_30m_wgs84_utm44N_WGS84ellipsoid_PenCorr.tif"))
        self.align_dem_path.set(os.path.join(base_path, "ASTER_3142026_30m_wgs84_utm44N.tif"))
        self.unstable_path.set(os.path.join(base_path, "all_glaciers_proj44N.shp"))
        self.glacier_path.set(os.path.join(base_path, "glaciers_1sqkmplus_proj44N.shp"))
        self.srtm_penetration_path.set(os.path.join(base_path, "PenSigma_3142026_30m_wgs84_utm44N.tif"))
        self.ref_date.set_date("22/02/2000")
        self.align_date.set_date("02/10/2025")
        self._update_years_default()

        for key in ["reference", "to-be-aligned", "unstable", "glaciers", "srtm_penetration", "all_glaciers"]:
            if key in self.input_entries:
                self.input_entries[key].config(fg="blue")

        try:
            self.param_vars[0].set("6")
            self.param_vars[1].set("80")
            self.param_vars[2].set("850")
            self.param_vars[3].set("60")
        except IndexError:
            messagebox.showwarning("Warning", "One or more parameters could not be set. Check param_vars index.")

        splash = tk.Toplevel(self.master)
        splash.title("Case Study Loaded")
        splash.geometry("400x120")
        splash_label = tk.Label(splash, text="✅ Case study data and parameters loaded.\n\nRunning the model now...", font=("Helvetica", 11))
        splash_label.pack(expand=True, fill="both", padx=20, pady=20)
        splash.after(2500, splash.destroy)

        self.master.after(3000, self.run_model)

    def show_license(self):
        license_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "LICENSE"))
        if not os.path.exists(license_path):
            messagebox.showerror("Error", "LICENSE file not found.")
            return

        try:
            with open(license_path, "r", encoding="utf-8") as file:
                content = file.read()
        except Exception as e:
            messagebox.showerror("Error", f"Could not read LICENSE file:\n{e}")
            return

        license_window = tk.Toplevel(self.master)
        license_window.title("License Agreement")
        license_window.geometry("1000x800")

        text_area = tk.Text(license_window, wrap=tk.WORD)
        text_area.insert(tk.END, content)
        text_area.config(state=tk.DISABLED)
        text_area.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)

        scrollbar = tk.Scrollbar(text_area, command=text_area.yview)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        text_area.config(yscrollcommand=scrollbar.set)

    def dem_similarity_test(self):
        ref_path = self.ref_dem_path.get()
        align_path = self.align_dem_path.get()

        if not os.path.exists(ref_path) or not os.path.exists(align_path):
            messagebox.showerror("Error", "Please provide valid DEM file paths.")
            return

        try:
            from core.dem_processing import check_same_grid
            _, _, details = check_same_grid(ref_path, align_path)
            messagebox.showinfo("DEM Similarity Test", "DEM Similarity Test Results:\n\n" + details)

        except Exception as e:
            messagebox.showerror("Error", f"Failed to open DEM files:\n{e}")

    def plot_raw_dem_difference(self):
        ref_path = self.ref_dem_path.get()
        align_path = self.align_dem_path.get()
        glacier_path = self.glacier_path.get()

        if not (os.path.exists(ref_path) and os.path.exists(align_path) and os.path.exists(glacier_path)):
            return

        try:
            with rio_open(ref_path) as ref, rio_open(align_path) as align:
                ref_data = ref.read(1).astype(float)
                align_data = align.read(1).astype(float)

                ref_data[ref_data == ref.nodata] = np.nan
                align_data[align_data == align.nodata] = np.nan

                dh = align_data - ref_data

                extent = [ref.bounds.left, ref.bounds.right, ref.bounds.bottom, ref.bounds.top]

            gdf = gpd.read_file(glacier_path)

            for widget in self.canvas_frame.winfo_children():
                widget.destroy()

            fig, ax = plt.subplots(figsize=(7, 6))
            im = ax.imshow(dh, cmap='coolwarm', extent=extent, vmin=-300, vmax=300)
            gdf.boundary.plot(ax=ax, edgecolor='black', linewidth=0.5)
            ax.set_title("Raw DEM Difference (Align - Reference)")
            fig.colorbar(im, ax=ax, label='Elevation Difference (m)')

            canvas = FigureCanvasTkAgg(fig, master=self.canvas_frame)
            canvas.draw()
            canvas.get_tk_widget().pack(fill="both", expand=True)

        except Exception as e:
            messagebox.showerror("Error", f"Failed to compute or display DEM difference:\n{e}")

    def plot_filtered_dem_difference(self):
        try:
            if not self.result or "dh_after_coreg_nmad" not in self.result["data"]:
                messagebox.showwarning("No Data", "Filtered DEM Difference not available. Please run the model first.")
                return

            dh = self.result["data"]["dh_after_coreg_nmad"]
            glacier_path = self.glacier_path.get()

            if not os.path.exists(glacier_path):
                messagebox.showerror("Error", "Valid glacier shapefile not found.")
                return

            gdf = gpd.read_file(glacier_path)
            extent = [dh.bounds.left, dh.bounds.right, dh.bounds.bottom, dh.bounds.top]

            for widget in self.canvas_frame.winfo_children():
                widget.destroy()

            fig, ax = plt.subplots(figsize=(7, 6))
            im = ax.imshow(dh.data, cmap='coolwarm', extent=extent, vmin=-300, vmax=300)
            gdf.boundary.plot(ax=ax, edgecolor='black', linewidth=0.5)
            ax.set_title("Filtered DEM Difference (NMAD Outlier Removal)")
            fig.colorbar(im, ax=ax, label='Elevation Difference (m)')

            canvas = FigureCanvasTkAgg(fig, master=self.canvas_frame)
            canvas.draw()
            canvas.get_tk_widget().pack(fill="both", expand=True)

        except Exception as e:
            messagebox.showerror("Error", f"Failed to plot filtered DEM difference:\n{e}")

    def plot_histogram_filtered_dem(self):
        if not self.result or "dh_after_coreg_nmad" not in self.result["data"]:
            messagebox.showerror("Error", "Filtered DEM not available. Please run the model first.")
            return

        dh = self.result["data"]["dh_after_coreg_nmad"]
        dh_values = dh.data.compressed()

        if len(dh_values) == 0:
            messagebox.showerror("Error", "No valid data in filtered DEM raster.")
            return

        for widget in self.canvas_frame.winfo_children():
            widget.destroy()

        fig, ax = plt.subplots(figsize=(7, 5))
        ax.hist(dh_values, bins=100, color='skyblue', edgecolor='black')
        ax.set_title("Histogram of Elevation Change (NMAD Filtered)")
        ax.set_xlabel("Elevation Change (m)")
        ax.set_ylabel("Pixel Count")
        ax.grid(True)

        plt.tight_layout()

        canvas = FigureCanvasTkAgg(fig, master=self.canvas_frame)
        canvas.draw()
        canvas.get_tk_widget().pack(fill="both", expand=True)

    def plot_histogram_glacier_masked(self):
        if not self.result or "dh_after_coreg_nmad" not in self.result["data"]:
            messagebox.showerror("Error", "Filtered DEM not available. Please run the model first.")
            return

        dh = self.result["data"]["dh_after_coreg_nmad"]
        glacier_path = self.glacier_path.get()
        ref_path = self.ref_dem_path.get()

        if not os.path.exists(glacier_path) or not os.path.exists(ref_path):
            messagebox.showerror("Error", "Valid glacier shapefile or reference DEM not found.")
            return

        try:
            glacier_outlines = gpd.read_file(glacier_path)
            with rasterio.open(ref_path) as src:
                glacier_mask = features.rasterize(
                    [(geom, 1) for geom in glacier_outlines.geometry],
                    out_shape=src.shape,
                    transform=src.transform,
                    fill=0,
                    dtype="uint8"
                ).astype(bool)

            masked_data = np.ma.masked_array(dh.data, mask=~glacier_mask)

            valid_values = masked_data.compressed()
            if len(valid_values) == 0:
                messagebox.showwarning("Warning", "No valid glacier pixels found in raster.")
                return

            for widget in self.canvas_frame.winfo_children():
                widget.destroy()

            fig, ax = plt.subplots(figsize=(7, 5))
            ax.hist(valid_values, bins=100, color='lightcoral', edgecolor='black')
            ax.set_title("Histogram of Elevation Change (Glacier Surface Only)")
            ax.set_xlabel("Elevation Change (m)")
            ax.set_ylabel("Pixel Count")
            ax.grid(True)

            plt.tight_layout()

            canvas = FigureCanvasTkAgg(fig, master=self.canvas_frame)
            canvas.draw()
            canvas.get_tk_widget().pack(fill="both", expand=True)

        except Exception as e:
            messagebox.showerror("Error", f"Failed to plot histogram:\n{e}")

    def plot_histogram(self, raster_key, title_suffix, glacier_only=False):
        if not self.result or raster_key not in self.result["data"]:
            messagebox.showerror("Error", f"Raster '{raster_key}' not available. Please run the model first.")
            return

        dh = self.result["data"][raster_key]
        glacier_path = self.glacier_path.get()
        ref_path = self.ref_dem_path.get()

        if glacier_only:
            if not os.path.exists(glacier_path) or not os.path.exists(ref_path):
                messagebox.showerror("Error", "Valid glacier shapefile or reference DEM not found.")
                return

            try:
                glacier_outlines = gpd.read_file(glacier_path)
                with rasterio.open(ref_path) as src:
                    glacier_mask = features.rasterize(
                        [(geom, 1) for geom in glacier_outlines.geometry],
                        out_shape=src.shape,
                        transform=src.transform,
                        fill=0,
                        dtype="uint8"
                    ).astype(bool)

                masked_data = np.ma.masked_array(dh.data, mask=~glacier_mask)
                values = masked_data.compressed()
            except Exception as e:
                messagebox.showerror("Error", f"Failed to apply glacier mask:\n{e}")
                return
        else:
            values = dh.data.compressed()

        if len(values) == 0:
            messagebox.showwarning("Warning", f"No valid data found for: {title_suffix}")
            return

        for widget in self.canvas_frame.winfo_children():
            widget.destroy()

        fig, ax = plt.subplots(figsize=(7, 5))
        ax.hist(values, bins=100, color='mediumseagreen' if glacier_only else 'steelblue', edgecolor='black')
        ax.set_title(f"Histogram of Elevation Change\n({title_suffix})")
        ax.set_xlabel("Elevation Change (m)")
        ax.set_ylabel("Pixel Count")
        ax.grid(True)

        plt.tight_layout()

        canvas = FigureCanvasTkAgg(fig, master=self.canvas_frame)
        canvas.draw()
        canvas.get_tk_widget().pack(fill="both", expand=True)


    def open_log_file(self):
        log_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "logs", "geodetic_pipeline.log"))

        if not os.path.exists(log_path):
            messagebox.showerror("Error", "Log file not found.")
            return

        try:
            if platform.system() == "Windows":
                os.startfile(log_path)
            elif platform.system() == "Darwin":
                subprocess.call(["open", log_path])
            else:
                subprocess.call(["xdg-open", log_path])
        except Exception as e:
            messagebox.showerror("Error", f"Failed to open log file:\n{e}")

    def plot_hypsometric_curve(self, raster_key):
        if not self.result or raster_key not in self.result["data"] or self.result["data"][raster_key] is None:
            messagebox.showerror("Error", f"Selected raster '{raster_key}' is not available. Please run the model first.")
            return

        dh2 = self.result["data"][raster_key]
        ref_path = self.ref_dem_path.get()
        glacier_path = self.glacier_path.get()

        if not os.path.exists(ref_path) or not os.path.exists(glacier_path):
            messagebox.showerror("Error", "Reference DEM or glacier shapefile not found.")
            return

        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")

                ref_dem = xdem.DEM(ref_path)
                start_date = self.ref_date.get_date()
                end_date = self.align_date.get_date()

                n_years = (end_date - start_date).days / 365.25
                if n_years <= 0:
                    messagebox.showerror("Error", "DEM date range must be greater than 0.")
                    return

                ddem = xdem.dDEM(dh2.copy(), start_time=start_date, end_time=end_date)
                ddem.data /= n_years

                glacier_outlines = gpd.read_file(glacier_path)
                with rasterio.open(ref_path) as src:
                    glacier_mask = features.rasterize(
                        [(geom, 1) for geom in glacier_outlines.geometry],
                        out_shape=src.shape,
                        transform=src.transform,
                        fill=0,
                        dtype="uint8"
                    ).astype(bool)

                ddem_bins = xdem.volume.hypsometric_binning(ddem[glacier_mask], ref_dem[glacier_mask])
                stds = xdem.volume.hypsometric_binning(ddem[glacier_mask], ref_dem[glacier_mask], aggregation_function=np.std)

                for widget in self.canvas_frame.winfo_children():
                    widget.destroy()

                fig, ax = plt.subplots(figsize=(8, 8))
                ax.grid(zorder=0)
                ax.axvline(x=0, color="black", linestyle="-", linewidth=1.5, zorder=1)
                ax.plot(ddem_bins["value"], ddem_bins.index.mid, linestyle="--", zorder=1)


                for bin in ddem_bins.index:
                    bin_mid = bin.mid
                    bin_median = ddem_bins.loc[bin, "value"]
                    bin_std = stds.loc[bin, "value"]
                    bin_top = bin.left
                    bin_bottom = bin.right

                    height = bin_top - bin_bottom
                    left = bin_median - bin_std
                    right = bin_median + bin_std

                    ax.barh(
                        y=bin_mid,
                        width=right - left,
                        left=left,
                        height=height,
                        zorder=2,
                        edgecolor="black",
                        color="lightgray"
                    )

                for bin in ddem_bins.index:
                    ax.vlines(ddem_bins.loc[bin, "value"], bin.left, bin.right, color="black", zorder=3)

                ax.set_xlabel("Elevation change (m / a)")
                ax.set_ylabel("Elevation (m a.s.l.)")
                from matplotlib.patches import Patch
                from matplotlib.lines import Line2D
                ax.legend(handles=[Line2D([0], [0], color="black", label="Median dh of each elevation band"),
                                   Patch(facecolor="lightgray", edgecolor="black", label="±1 standard deviation")],
                          loc="lower right")

                ax2 = ax.twiny()
                ax2.barh(
                    y=ddem_bins.index.mid,
                    width=ddem_bins["count"] / ddem_bins["count"].sum(),
                    left=0,
                    height=(ddem_bins.index.left - ddem_bins.index.right),
                    zorder=2,
                    alpha=0.2,
                )
                ax2.set_xlabel("Normalized area distribution (hypsometry)")

                plt.tight_layout()

                canvas = FigureCanvasTkAgg(fig, master=self.canvas_frame)
                canvas.draw()
                canvas.get_tk_widget().pack(fill="both", expand=True)

        except Exception as e:
            messagebox.showerror("Error", f"Failed to generate hypsometric plot:\n{e}")

