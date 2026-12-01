# Output Formats

`TopoPyScale` includes a number of functions to export the downscaled timeseries to be compatible with some established energy and mass balance land-surface models for snow and permafrost physics, or hydrology. All these functions are available into the file `topo_export.py` and are integrated to the class `topoclass`. `TopoPyScale` also exports the topographical parameters it relies on to compute corrections in the file `ds_param.nc`, with the corresponding list of points (or clusters) in the file `df_centroids.pckl`. 

## Downscaled Timeseries

With `toposcale.physics_checks: True`, or after `mp.check_physics()`, the file `outputs/physics_checks.csv` reports the physics-consistency checks of the downscaled timeseries. See [Physics Checks](09_physics_checks.md).

### Zarr store
All downscaled timeseries are written to one zarr store, `outputs/downscaled/down.zarr` (name set by `outputs.file.zarr_store`). It has the dimensions `(point_name, time)` and carries the point attributes (`elevation`, `slope`, `aspect`, `svf`, `lat`, `lon`, `x`, `y`) as coordinates. Data are stored as float32, in chunks of up to 10 points × one time block, grouped in shards of `toposcale.point_block` points.

```python
from TopoPyScale import topo_utils as tu

ds = tu.read_downscaled('outputs/downscaled/down.zarr')   # lazy, with Dask
ds.t.sel(point_name='12').plot()
```

`Topoclass` loads the store into `mp.downscaled_pts`, which all export functions below use.

### Exports of a project
The exports listed in `outputs.exports` of `config.yml` are written by `mp.run()` (or `topopyscale run`) after the downscaling, or by `mp.export()`:

```yaml
outputs:
  exports:
    - netcdf
    - fsm
    - cryogrid: {precip_partition: continuous}    # options: the arguments of mp.to_cryogrid()
```

| Name | Method | Files |
|---|---|---|
| netcdf | `mp.to_netcdf()` | all points in `output.nc` |
| fsm | `mp.to_fsm()` | `FSM_pt_*.txt` |
| fsm2oshd | `topo_export.to_fsm2oshd()` | met files and namelists per point; needs the option `ds_tvt` |
| cryogrid | `mp.to_cryogrid()` | `Cryogrid_pt_*.nc` |
| crocus | `mp.to_crocus()` | `CROCUS_pt_*.nc` |
| surfex | `mp.to_surfex()` | `FORCING*.nc`, the years of the project period unless `year_start`/`year_end` are given |
| snowmodel | `mp.to_snowmodel()` | `Snowmodel_stn_*.csv` |
| snowpack | `mp.to_snowpack()` | `smet_pt_*.smet` |
| geotop | `mp.to_geotop()` | `meteo_*.txt` |
| tc | `topo_export.to_TC()` | `TC_pt_*.txt` |
| musa | `mp.to_musa()` | `musa_grid/` or `musa_points/` |

`outputs/exports.json` records, for each export, the downscaled store and options it was written from and the files it wrote. An export is written again only when the store or its options changed, or one of its files is missing; `mp.export(force=True)` or `topopyscale run --from exports` writes it anyway. `mp.export('snowpack')` writes one export, with options as keyword arguments.

### Writing one file per point, in parallel
The exports that write one file per point (FSM, FSM2oshd, CryoGrid, CROCUS, SnowModel, SNOWPACK, GEOtop, T&C) read the store by blocks of consecutive points, aligned on its chunks: each block is read once, instead of once per point and variable. The blocks are shared between `project.parallelization.setting.multicore.CPU_cores` processes, as formatting the files is what takes time. The files do not depend on the number of processes.

```python
mp.to_fsm()                                 # CPU_cores processes
te.to_fsm(mp.downscaled_pts, 'outputs/FSM_pt_*.txt', n_jobs=8)   # or n_jobs given directly
```

For 500 points over one hourly year, `to_fsm()` takes 25 s in one process instead of 50 s, and 16 s with two; `to_cryogrid()` takes 15 s and 8 s instead of 47 s. Each further core shares the formatting. The processes are joblib's loky workers: scripts need no `if __name__ == '__main__':` guard.

### Netcdf files
It is possible to export netcdf files for a list of given variables with `mp.to_netcdf()`.

### FSM Format
`mp.to_fsm()` writes one met file per point for [FSM](https://github.com/RichardEssery/FSM). The tools to run FSM are in `sim_fsm.py`.

### Cryogrid Format
[Cryogrid](https://github.com/CryoGrid/CryoGrid) is a model used for simulating the thermal regime of the ground, particularly applied to permafrost and hydrological application.

### MuSa Format
[MuSa](https://github.com/ealonsogzl/MuSA) is an assimilation toolbox for snow modeling. `mp.to_musa()` writes a folder `outputs/musa_<layout>/` that MuSA reads as it is. Two layouts are available:

| `layout` | MuSA grid | coordinates (`forcing_dim_names`) | MuSA result file `cell_<i>_<j>.pkl.blp` |
|---|---|---|---|
| `grid` (default) | the DEM grid of `ds_param.nc`: every DEM cell gets the forcing of its TopoSUB cluster | `northing`, `easting` (DEM coordinates) | DEM cell at `northing[i]`, `easting[j]` of `mask.nc` |
| `points` | a list of the points or TopoSUB clusters | `y` = point id, `x` = [0] | `i`-th point, sorted by point id (`j` = 0) |

- `grid` is fully distributed and needs the `toposub` sampling method. DEM cells without a cluster get NaN forcing and are not simulated. `bbox=[xmin, xmax, ymin, ymax]`, `stride` and `cell_mask` (a boolean array on the DEM grid, e.g. a catchment or the footprint of observations) restrict the cells to simulate.
- `points` is the layout for point sampling, or to run each TopoSUB cluster once. The point id is the number in `point_name` (and in the `down_pt_<point_name>.nc` files): 0..N-1 for `toposub`, 1..N for `points` sampling. So with `toposub`, `cell_<i>_0` is cluster `i`.

A grid cell holds exactly the timeseries of its cluster in `points`. With the same forcing and perturbations and without observations, MuSA gives every cell of a cluster the same result, so `points` is much cheaper for open-loop runs: map its results back to the DEM with `point_name` in `ds_param.nc`. `grid` is for assimilating observations that differ between DEM cells.

Files in the folder:

- `forcing/YYYY-MM-DD.nc`: daily files with `SW`, `LW` (W m-2), `precip` (kg m-2 s-1), `t` (K), `RH` (%), `ws` (m s-1) and `p` (Pa), the units MuSA expects with its default `forcing_multiplier`. MuSA reads every `*.nc` file in this folder (`nc_forcing_path`), so keep other files out of it.
- `mask.nc`: 1 for the cells to simulate, NaN for the cells to skip (`nc_maks_path`). Set cells to NaN to run a subset.
- `DEM.nc` (`grid`): elevation on the same grid (`dem_path`).
- `points_meta.csv` (`points`): for each point the MuSA result file (`musa_cell`), the point id (`musa_y`), `musa_x` = 0, `point_name`, and its x, y, lon, lat, elevation, slope, aspect and svf (slope and aspect in radians, aspect 0 = south, positive towards east).

The variables are in the units MuSA expects, so its `forcing_multiplier` and `forcing_offset` keep their defaults: `RH` is `100 * q_2_rh(t, p, q)` and `precip` is `tp` divided by the timestep in seconds. The matching settings in MuSA's `config.py` are:

```python
nc_forcing_path = "<path>/forcing/"
nc_maks_path = "<path>/mask.nc"
dem_path = "<path>/DEM.nc"  # grid, if MuSA needs the DEM
nc_dem_varname = "DEM"
forcing_var_names = {"SW_var_name": "SW", "LW_var_name": "LW", "Precip_var_name": "precip",
                     "Press_var_name": "p", "RH_var_name": "RH", "Temp_var_name": "t", "Wind_var_name": "ws"}
forcing_dim_names = {"lat_forz_var_name": "northing",  # "y" for points
                     "lon_forz_var_name": "easting",   # "x" for points
                     "time_forz_var_name": "time"}
date_ini, date_end, dt  # as returned by to_musa(): first and last timestep, timestep in seconds
```

MuSA also needs observation files on the same grid as `mask.nc`, even for an open-loop run. They are not written by `to_musa()`: set them with `nc_obs_path`, `obs_var_names` and `dates_obs`.

```python
meta = mp.to_musa()                           # grid, full DEM, all timesteps
mp.to_musa(bbox=[xmin, xmax, ymin, ymax], start='2020-01-01', end='2020-01-05 23:00')
mp.to_musa(layout='points')
```

### Snowmodel Format
Snowmodel is a snow model focused on wind redistribution. 

### CROCUS Format
[CROCUS](https://gmd.copernicus.org/articles/5/773/2012/gmd-5-773-2012.pdf) is a 1D physical model developed by Meteo France to simulate the evolution of snowpack state variables and snow metamorphic path.

### SURFEX Format
[Surfex](http://www.cnrm.meteo.fr/surfex/) is a land -surface model devellopped at Météo-France by the Centre Nationale de Recherche Mtéorologique (CNRM). CROCUS is a snow module within Surfex.

The CROCUS and SURFEX files hold the slope in degrees and the aspect in degrees clockwise from north (0 = north, 90 = east), as SURFEX reads them. 

### SNOWPACK Format
[SNOWPACK](https://www.slf.ch/en/services-and-products/snowpack.html) is a physical model developped at SLF, Switzerland to simulate the evolution a snowpack state variables and snow metamorphic path.

### GEOTOP Format
Geotop is a hydrological model

## The report

`mp.run()` ends by writing `report.html` in the outputs folder: one file holding its data and code, which opens in any browser without a server or a network, so it can be copied from a cluster and opened on a laptop. It shows the outputs that exist, from any step on (`topopyscale run --until sampling` then shows the clusters before the downscaling):

- the project: period, points, ERA5 time step, variables, the TopoPyScale that made the outputs;
- a map of the DEM, shaded by the relief, coloured by elevation, slope, sky view factor, an [extra layer](07_features.md#extra-layers) (the three most extensive classes of a categorical one), or a downscaled variable. With clusters, each DEM cell takes the colour of its cluster, or with `sampling.toposub.mapping: fuzzy` the weighted mean of its four nearest clusters. Temperatures are blue below 0 °C and red above. Crosses mark the ERA5 grid nodes over and around the DEM. A downscaled variable is shown three ways:
    - **Period**: its mean over the period (the total for precipitation, the snowfall share with `precip_phase`);
    - **By date**: its daily mean (daily total for precipitation) on the date of a slider, with a play button. The colour scale is the same for every date, so that dates compare;
    - **Hour of day**: its mean at an hour of the day (UTC), month by month: the diurnal cycle, e.g. the shortwave of the slopes facing east in the morning and west in the afternoon;
- for the point clicked, on the map or in the table: its terrain and its series against the domain mean (clusters weighted by their area), or its diurnal cycle in the *Hour of day* view. A dashed line marks the date or hour of the map, and a click on a chart shows the map of that variable at that date or hour. The csv button downloads what the charts show;
- the table of the points, sortable; the state of the outputs (`mp.status()`); the physics checks; the exports; and the complete configuration (`reproduce.yml`).

![The report of the Finse example](img/report_finse.png)

`mp.report()` or `topopyscale report` write it at any time, `outputs.report: False` stops `mp.run()` from writing it.

Its size is bounded by `max_values` (3 million values by default, about 8 MB). The series of every point are embedded at the finest step that fits: daily, else weekly, monthly or yearly, the maps over time and the charts following that step. When it is coarser than daily (more than 3 years, or many points), daily series are added for a subset of the points, spread over the elevations, and for the points asked for: `mp.report(points=['012', '045'])` or `topopyscale report --points 012 045`. The diurnal cycle takes at most a third of `max_values`, by month when it fits. For 1000 clusters over 3 months, all daily: 2.7 MB, written in 2 s; for 4000 points, 6.8 MB in 6 s.

## Supplementary files

- `ds_param.nc`: this file includes elevation, slope, aspect (zero pointed to South), sky view fraction, and cluster map when using `toposub`.
- `df_centroids.pckl`: a pandas dataframe (saved as pickle) containing information relevant at the point scale.In case of `toposub`, this table is the list of the clusters' centroids.
- `ds_solar.nc`: solar geometry and top-of-atmosphere irradiance of the points, only written by `mp.compute_solar_geometry()` with `toposcale.save_solar_geometry: true` (the downscaling computes it block by block)
- `report.html`: the report of the project, see [The report](#the-report).
- `memberships.nc`: with `sampling.toposub.mapping: fuzzy`, the nearest clusters of each DEM cell and their weights (`member_ind`, `member_weight`), see [Crisp or fuzzy mapping](07_features.md#crisp-or-fuzzy-mapping).
- `reproduce.yml`: the complete configuration of the project and the software that made the outputs (TopoPyScale version and git commit, Python, packages), updated by each step; `topopyscale run outputs/reproduce.yml` makes the same outputs again. See [Reproducing a run](02_quickstart.md#reproducing-a-run).
- `da_horizon.nc`: horizon angles of the points [rad], dimensions (`azimuth`, `point_name`), with the point coordinates `x`, `y`. Azimuth in degrees: 0 = south, 90 = east, ±180 = north. See [Horizons](07_features.md#horizons).


