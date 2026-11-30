# Release notes

## 1.3.0 (in development)

### New

- **Snowfall and rainfall in the downscaled store**: `toposcale.precip_phase.method: wet_bulb` splits `tp` into `snowfall` and `rainfall` on the wet-bulb temperature of each point (Wang et al. 2019), or on its air temperature (`air_temperature`), with a linear ramp between `t_snow` and `t_rain` and, for the wet bulb, all rain above an air temperature `t_air_max`. The defaults (−0.5, 2.5 and 4 °C) are those of TopoPyScale2. Off by default: stores of 1.2 stay up to date (see [Precipitation](12_variables.md#precipitation)).
- **ERA5 from Google's public archive, without an account**: `climate.era5.data_repository: google` reads ARCO-ERA5 anonymously over HTTPS and writes the same store as the CDS. Only the latitude rows of the domain are transferred: 0.44 MB of each 49.8 MB daily file for the Finse domain at 1h, about 18 MB per day with 7 pressure levels (see [Dataset Sources](04_datasetSources.md#from-googles-public-archive-no-account)). `google_root` reads a mirror or a mounted bucket. `fetch_era5_google_from_zarr()`, unfinished, is deprecated.
- **Report of a project**: `mp.run()` ends by writing `outputs/report.html`, one file that opens in a browser without a server or a network: a map of the DEM with the clusters or points coloured by a terrain parameter or a downscaled variable, and the ERA5 grid nodes; the series of the point clicked against the domain mean; the table of the points; the state of the outputs, the physics checks, the exports and the configuration. Also `mp.report()` and `topopyscale report`; `outputs.report: False` turns it off. Its size is bounded (2.5 million values of series, 700 cells of map): 1.8 MB for 1000 clusters over 3 months (see [The report](05_outputs.md#the-report)).
- **Known limitations**: a page of what TopoPyScale does not do, or does poorly, with numbers measured on the Finse example: warm bias in calm hours (+6.2 °C below 2 m/s of wind, +0.9 °C with `redcapp`), wind and precipitation at Finsevatne, the error of TopoSUB clusters against every pixel downscaled on its own (15 to 1000 clusters), speed and memory (see [Known limitations](14_limitations.md)). The scripts are in `doc/limitations/`.

### Fixes

1. **CROCUS and SURFEX exports: north and south were swapped in the aspect.** They wrote TopoPyScale's aspect (0 = south) labelled as degrees from north. They now write the azimuth clockwise from north (0 = north, 90 = east). Exports written by earlier versions are written again at the next `mp.run()` or `mp.export()`, as their format version changed (`topo_export.EXPORT_VERSIONS`).
2. The aspect convention is stated where it was missing: the attributes of `aspect`, `aspect_cos` and `aspect_sin` in `ds_param.nc`, and the docstring of `topo_param.gradient_d8()`, which said clockwise from north. The values are unchanged: 0 = south, positive towards east, as the documentation said. `topo_param.aspect_from_north()` converts it.
3. The SURFEX export no longer fails on a store of target variables (`outputs.variables`) that lacks some of the variables it removes.

## 1.2.0

TopoPyScale 1.2 makes a project quicker to set up and to run, without removing any option.

### Highlights

- **Short config.yml**: only `project.start`, `project.end`, `dem.file`, `dem.epsg` and `n_clusters` (or the csv of points) must be given; every other key takes its default. The defaults, types and allowed values of all keys are one table, `config_schema.SCHEMA`, instead of fallbacks spread over the code. `project.cpu_cores` is short for `project.parallelization.setting.multicore.CPU_cores`. See [Defaults, checks and overrides](03_configurationFile.md#defaults-checks-and-overrides).
- **Pressure levels from the DEM**: without `plevels`, ERA5 is fetched from 1000 hPa up to the first level above the highest DEM cell plus 500 m.
- **Checked when created**: `Topoclass` checks every value before any download or computation, and lists all the problems at once, with the closest allowed value (`ConfigError`).
- **Overrides from Python**: `Topoclass('config.yml', overrides={'sampling.toposub.n_clusters': 30})`, or a dictionary instead of a file.
- **Target variables**: `outputs.variables` lists what a project needs (e.g. `[t]`), and TopoPyScale works out what it takes from a dependency table (`variables.py`): only the ERA5 fields these variables need are fetched (`[t]`: `z` and `t` on pressure levels, no surface field), the sky view factor and the horizons are computed only if they need them, and only they are downscaled. The exports add the variables they read. Adding a variable later fetches only the ERA5 fields it lacks. A variable downscaled alone has the same values as with all the others (see [What each variable takes](12_variables.md#what-each-variable-takes)).
- **Downscaling over time**: a later `project.end` downscales only the new time steps, and a run stopped half way resumes where it stopped. `get_era5()` stamps each time step it writes with new values, so a `realtime` project downscales each day the new day and the ERA5T days revised, not the whole period (it emptied `outputs/downscaled/` at each run before). The store is the same, value for value, as one computed at once (see [Downscaling over time](02_quickstart.md#downscaling-over-time)).
- **One command**: `topopyscale init` creates a project folder with a short `config.yml`, `topopyscale check` checks it and shows the state of the outputs, `topopyscale run` runs every step and the exports of the new key `outputs.exports` (e.g. `[netcdf, fsm]`). In Python, `mp.run()` does the same, `mp.run(until='sampling')` stops after a step, and `mp.export('cryogrid', ...)` writes one export (see [Quick Start](02_quickstart.md)).
- **The outputs in one place**: `mp.terrain`, `mp.points`, `mp.horizons` and `mp.downscaled`, read from the outputs folder when first used, so a project run earlier can be explored without running a step (see [The outputs in Python](02_quickstart.md#the-outputs-in-python)). `mp.toposub`, `mp.plot` and the earlier names (`mp.downscaled_pts`, `mp.da_horizon`) read the same data.
- **Wind downscaling of Helbig et al. (2017)**: `toposcale.wind_downscaling.terrain: helbig` scales the ERA5 10 m wind of the blend by the factor of the paper, from the Laplacian of the elevations and the mean square slope over 30 m: ridges faster, hollows and steep slopes slower. It needs `surface_blend` (see [Variables](12_variables.md#wind)).
- **Wind terrain factors on large DEMs**: `liston_elder` and `helbig` read the DEM by blocks of rows, with a memory of about 100 MB whatever its size (6000 × 6000 cells: 2 to 4 s; it took more than 7 GB before). The values are the same.
- **Interactive setup and config builder**: `topopyscale init` asks in the terminal for what is not given on the command line (and with `-i` for every key, the advanced options by group), checking each answer as it is given. The [config builder](13_config_builder.md) of the documentation does the same in a browser, showing what the target variables take. Both are generated from the code (see [Interactive setup](02_quickstart.md#interactive-setup)).
- **Reproducible runs**: each output records the software that made it (TopoPyScale version and git commit, Python, packages; `made with` in `mp.status()`), and `outputs/reproduce.yml` holds the complete configuration used with that software: `topopyscale run outputs/reproduce.yml` makes the same outputs again, after installing the TopoPyScale it gives (see [Reproducing a run](02_quickstart.md#reproducing-a-run)).
- **Steps that know when to rerun**: each output records what it was made from (settings, input files and the outputs before it). A step reuses its output when none of these changed, recomputes it otherwise, and the steps after it follow: changing `n_clusters` recomputes the clusters, horizons and downscaling but not the DEM parameters; changing `project.end` recomputes only the downscaling. `mp.status()` shows which outputs are up to date and what changed; `mp.update(...)` changes the configuration of a project in Python. Deleting outputs by hand, or `clean_outputs`, is no longer needed (see [Rerunning a project](02_quickstart.md#rerunning-a-project)).

### Upgrading from 1.1

1. A value TopoPyScale cannot use now stops `Topoclass` with a `ConfigError` (for instance `diffuse_model: hay-davies`), where it failed later or was ignored.
2. A missing `climate.era5` section is no longer reported: its keys take their defaults.
3. **Outputs of 1.1 and earlier** have no record of what they were made from. `ds_param.nc` and `df_centroids.pck` are reused as before, with a message, and `da_horizon.nc` if it holds the same points; delete them to recompute them. The downscaled store is recomputed once (1.1 recomputed it at every run), then reused while nothing changes.
4. `downscale_climate()` reuses an up-to-date store instead of writing it again, and then does not rerun the physics checks: run `mp.check_physics()` to check it again.
5. A missing DEM is downloaded by the first step that needs it (`get_era5()`, `compute_dem_param()`), not when `Topoclass` is created. Its extent was garbled in 1.1 (`project.extent` given and no DEM), which made `get_era5()` fail: fixed.
6. The downscaled store has its time chunk of `toposcale.time_block` (one year) even for a shorter period, and a root attribute `topopyscale_time_steps`.
7. `ERA5.zarr` tracks each variable: `filled_<v>` (time steps written) and `written_<v>` (when they were last written with new values), instead of each stream (`filled_plev` and `filled_surf` are kept). Stores of 1.1 get these flags from their streams when first opened, with unknown (zero) stamps. A variable added to a store is fetched alone, where 1.1 fetched its whole stream again. A project fetches only the variables it needs: those another project added to a shared store (`climate.<source>.zarr_store`) are left to the projects that need them.
8. `compute_dem_param()` returns the DEM parameters as stored in `ds_param.nc` (packed on 16 bits), also when it has just computed them: the points are the same whether `ds_param.nc` was computed in this run or read from an earlier one. They can differ slightly from 1.1 (by the packing, e.g. 1 cm of elevation). Parameters added to an existing file are computed from the DEM, not from the packed elevation.
9. The physics check of the centroid aspect leaves out clusters whose aspects cancel out (all directions, e.g. the top of a cone).
10. `mp.plot` reads the data of the project: `mp.plot.map_variable()` works on a project loaded from its outputs, and `Plotting()` can be created alone (its `__init__` was misspelled). `mp.toposub.dem_path` and `mp.toposub.project_directory` come from the configuration and cannot be set.
11. `mp.status()` has a column `made with` (the TopoPyScale that made each output), and every step that writes an output updates `outputs/reproduce.yml`. The software in the provenance records is not compared: outputs are not recomputed when a package changes.

## 1.1.0

The first release since 0.3.3. Version 1.0.0 was prepared but not published: when upgrading from 0.3, read the notes of 1.0.0 below too, then those of 1.1.0.

TopoPyScale 1.1 keeps the memory of long runs bounded, sums the accumulated ERA5 fields at 3 h and 6 h time steps, and adds options for the radiation and the wind. It also reports what it does through a log, checks `config.yml`, and runs its tests on GitHub.

### Highlights

- **Messages and log file**: every module reports through Python `logging`. `project.verbose` sets what the terminal shows (default: progress), and each run writes a time-stamped log to `outputs/logs/` (`project.log_file`), with the warnings of the libraries. Warnings that earlier versions silenced globally are visible again (see [Configuration](03_configurationFile.md#messages-and-log-file)).
- **config.yml checked**: unknown keys are reported with the closest documented key, renamed or removed keys with what replaces them. A missing config file raises a clear error.
- **Tests on GitHub**: the test suite and a lint for undefined names and syntax errors run on every push and pull request (GitHub Actions).
- **Solar geometry block by block**: the downscaling computes the solar geometry of each block of points and time steps and no longer needs `ds_solar.nc`, which held points × time steps values (about 8 GB for 1000 points and 30 years). `toposcale.save_solar_geometry: true` still writes it for plots and analysis. The physics checks read the outputs by blocks of time steps and compute the geometry the same way; the exports cap the memory of a block of points.
- **3 h and 6 h time steps**: the accumulated fields (precipitation, radiation) are fetched hourly and summed over each time step, instead of taking the hour ending at the stamp times the time step. An hourly store downscaled at 3 h or 6 h is summed the same way (see [Features](07_features.md#fetching-era5-data-from-cds)).
- **Precipitation factors in the Southern Hemisphere**: the monthly coefficients of MicroMet follow the season (shifted by six months south of the equator).
- **Radiation options** (see [Features](07_features.md#direct-and-diffuse-shortwave)): direct/diffuse split from the ERA5 direct radiation `fdir` (`toposcale.direct_diffuse: era5`); Hay–Davies circumsolar diffuse on slopes (`diffuse_model: hay_davies`); shortwave reflected by the surrounding terrain (`SW_terrain_albedo`, output `SW_terrain`); terrain longwave from the air temperature of the point (`LW_terrain_temperature: air`, the new default). The terrain temperature and albedo can also be given per point and time step, the hook for a snow model run on the points.
- **Wind options** (see [Features](07_features.md#wind)): blending with the ERA5 10 m wind (`wind_downscaling.surface_blend`) and the slope and curvature factors of MicroMet (`wind_downscaling.terrain: liston_elder`).
- **Fixes**: `to_netcdf()` wrote missing values of packed variables as plausible numbers (e.g. 2000 m for a missing elevation): they are now written as missing. `fetch_dem` and `sim_fsm` referred to undefined names on some paths; `to_fsm2()`, unfinished, now says so (use `to_fsm2oshd()`). `get_era5()` reads earlier ERA5 files that cover a larger box or more pressure levels than the request, such as those of the examples, instead of downloading them again. The maps of downscaled points (`topo_plot.map_variable`, `map_clusters`, `mp.toposub.plot_clusters_map()`) and `write_landform()` work with the zarr store and the cluster labels stored as point names. `to_cryogrid()`, `to_crocus()` and `to_surfex()` take the `lat`/`lon` columns of `df_centroids`. The physics check of the direct beam in terrain shadow tests the sun at the sub-steps of the window, as the downscaling shades it: the sun passing between two ridges was reported as an error.

### Upgrading from 1.0

1. **Solar geometry**: `mp.compute_solar_geometry()` only writes `outputs/ds_solar.nc` with `toposcale.save_solar_geometry: true` (it logs a message otherwise), and `mp.ds_solar` stays `None`. Pass `epsg=` to `topo_checks.run_all_checks()` when `df_centroids` has no `lon`/`lat` columns.
2. **Terrain longwave**: with `LW_terrain_contribution: True`, the terrain now emits at the air temperature of the point. Set `LW_terrain_temperature: fixed` for the results of 1.0.
3. **3 h and 6 h ERA5 stores** written by 1.0 hold the hour ending at each stamp: the downscaling uses them with a warning, and `get_era5()` refuses them. Delete the store to fetch the sums.
4. **Southern Hemisphere** projects with `precip_lapse_rate: True` get different precipitation factors.
5. **Example configs**: `project.CPU_cores` is not read, so the examples ran on one core. Use `project.parallelization.setting.multicore.CPU_cores`; the config check reports the key. The [examples](https://github.com/ArcticSnow/TopoPyScale_examples) are updated for 1.1.
6. **Messages** go to the log instead of `print()`. Set `project.verbose: False` for warnings only.

## 1.0.0 (not published)

TopoPyScale 1.0 checks the physics of its outputs, fixes the errors those checks found, and replaces the slow or fragile parts of the workflow.

### Highlights

- **Physics-consistency checks** of the downscaled outputs (`mp.check_physics()`, `toposcale.physics_checks`, see [Physics Checks](09_physics_checks.md)), and a test suite running the code on synthetic ERA5 with known answers.
- **Corrected physics**: elevation scaling and timing of the shortwave, terrain shading scaled by the sunlit part of each hour, aspect of clusters, rain/snow partition, bilinear interpolation, bounded precipitation factor, units, humidity precision and the conversions of the exporters.
- **Zarr downscaling engine**, vectorized over blocks of points: one year of 2,400 points in 13 s on 2 cores, written to one store, `outputs/downscaled/down.zarr`.
- **Terrain without topocalc**: sky view factor and horizon maps by a line sweep (numba kernel, 11 s for the Davos DEM on one core), horizons of the points along straight rays from their exact positions.
- **Surface-effect correction** of temperature and humidity (REDCAPP, DReaMIT), off by default, and `surface_calib` to fit it for a new region (see [Features](07_features.md#surface-effect-correction-of-air-temperature)).
- **ERA5 straight to zarr**: one CDS request per month instead of per day, at most 10 at a time, each file checked and written once to `ERA5.zarr` by the main thread, failed downloads retried, and reruns fetching only what is missing. No daily or yearly files, no CDO (see [Features](07_features.md#fetching-era5-data-from-cds)).
- **ERA5 from NCAR GDEX** as an alternative to the CDS (`climate.era5.data_repository: gdex`).
- **Parallel exports**: the per-point exports (FSM, FSM2oshd, CryoGrid, CROCUS, SnowModel, SNOWPACK, GEOtop, T&C) read the store by blocks of points and write their files from `CPU_cores` processes: `to_fsm()` 2× faster in one process, and faster with each core (see [Outputs](05_outputs.md#writing-one-file-per-point-in-parallel)). `to_crocus()` and `to_micromet_single_station()` / `mp.to_snowmodel()` work again (they failed on undefined variables), and CROCUS files hold their point on a `Number_of_points` dimension.

### Upgrading from 0.3

1. **Environment**: topocalc and CDO are no longer needed. numba, scipy, pyyaml and joblib are new dependencies, installed with TopoPyScale.
2. **config.yml**: see [Updating an older config.yml](03_configurationFile.md#updating-an-older-configyml): keys no longer read, `1H` becomes `1h`, `project.split` and `outputs.file.downscaled_pt` are gone.
3. **Delete `outputs/ds_solar.nc`**: the solar geometry is now averaged over the accumulation window and stored as float32. An old file prints a warning.
4. **Delete `outputs/ds_param.nc`** to get the new sky view factor (median change about 0.003 from topocalc). An existing file is kept as is.
5. **Horizons**: `outputs/da_horizon.nc` now holds the horizons of the points, `(azimuth, point_name)`. A full-grid file of 0.3 is recomputed automatically.
6. **Outputs**: the downscaled points are in `outputs/downscaled/down.zarr` instead of one netcdf file per point. Read them with `mp.downscaled_pts` or `topo_utils.read_downscaled()`; the exporters read the store.
7. **Results change**: shortwave (elevation, timing, cluster aspect, top-of-atmosphere irradiance, hours in which the sun crosses the horizon), `interp_method: linear` (now bilinear) and precipitation at large elevation differences (factor bounded within [1/5, 5]). Re-run the downscaling before comparing with results of 0.3.
8. **ERA5**: `mp.get_era5()` writes `inputs/climate/ERA5.zarr` directly. Data already in `yearly/` or `daily/` are read into it instead of being downloaded again; the folders can be deleted afterwards. `retrieve_era5()` and `retrieve_era5_gdex()` are replaced by `fetch_era5.fetch_era5_to_zarr()`. Relative humidity on pressure levels is no longer downloaded (pass `varoi_plev` to `FetchERA5` to get it), and `rm_daily` and `cds_output_format` are no longer read.
