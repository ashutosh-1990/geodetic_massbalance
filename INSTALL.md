# Installation

Needs Windows and Anaconda (or Miniconda). Type the commands in the **Anaconda Prompt**.

1. Go to the tool folder (the one with `run_gui.py` and `environment.yml`). Replace the path below with the location of this folder on your computer:
   ```
   cd /d "C:\path\to\tool_folder"
   ```
2. Create the environment (once):
   ```
   conda env create -f environment.yml
   ```
3. Activate it and start the tool:
   ```
   conda activate geodetic_model_env
   python run_gui.py
   ```

Next time, only step 3 is needed (from the tool folder).
To try the tool, press **Case Study** in the window.

ERA5-Land snowfall data (for the snow correction) is not included: put it in `data\era5land_snowfall\` in the format described in `era5landsnowfall_grib_format.txt`.
