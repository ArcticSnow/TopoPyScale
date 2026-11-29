# Quick Start

## Basic usage

From a terminal, in three commands:

```bash
# a project folder with a short config.yml, the DEM copied to inputs/dem/
topopyscale init my_project --dem my_dem.tif --start 2020-10-01 --end 2021-09-30 --clusters 50 --cores 4
cd my_project
topopyscale check        # checks config.yml, shows what is set and the state of the outputs
topopyscale run          # ERA5, DEM parameters, clusters, horizons, downscaling and exports
```

`topopyscale run` reuses what is up to date (see [Rerunning a project](#rerunning-a-project)): after editing `config.yml`, run it again. Options: `--until sampling` stops after a step (to look at the clusters first), `--from horizons` recomputes a step and those after it, `--start`/`--end` change the period, `--cores` the CPU cores, and `--set key=value` any value of the config (`--set sampling.toposub.n_clusters=80`). `python -m TopoPyScale` is the same command.

The same in Python:

```python
from TopoPyScale import topoclass as tc

mp = tc.Topoclass('config.yml')
mp.run()                     # mp.run(until='sampling'), mp.run(rerun_from='horizons')
mp.downscaled_pts            # the downscaled points (xarray dataset, from outputs/downscaled/down.zarr)
```

The exports written after the downscaling are those of `outputs.exports` in `config.yml`, e.g. `exports: [netcdf, fsm]` (netcdf, fsm, fsm2oshd, cryogrid, crocus, surfex, snowmodel, snowpack, geotop, tc, musa; see [Outputs](05_outputs.md)). `mp.export('cryogrid', precip_partition='continuous')` writes one with other options.

### Downscaling some variables only

`outputs.variables` lists the target variables of a project, all of them by default. TopoPyScale works out what they take and does only that:

```yaml
outputs:
  variables: [t]          # air temperature: ERA5 z and t on pressure levels, no surface field,
                          # no sky view factor, no horizons, no solar geometry
```

`[t, SW]` adds the surface pressure and shortwave of ERA5, the sky view factor and the horizons; `[tp]` needs no pressure level. The variables the exports read are added (FSM reads `t`, `q`, `p`, `ws`, `tp`, `SW`, `LW`). `topopyscale check` shows what the targets take, and the table of [What each variable takes](12_variables.md#what-each-variable-takes) gives the details.

Adding a variable later fetches only the ERA5 fields it lacks: the ERA5 store keeps the others. The downscaled store is computed again with all the targets, as its settings changed; adding the sky view factor computes the points again (they get its value). Each variable has the same values as in a project that downscales all of them.

### The outputs in Python

| Attribute | Output | File |
|---|---|---|
| `mp.terrain` | DEM parameters (elevation, slope, aspect, svf) and cluster maps | `outputs/ds_param.nc` |
| `mp.points` | points or cluster centroids, with their parameters and horizons | `outputs/df_centroids.pck` |
| `mp.horizons` | horizon angles of the points | `outputs/da_horizon.nc` |
| `mp.downscaled` | downscaled points, `(point_name, time)` | `outputs/downscaled/down.zarr` |

Each is read from its file the first time it is used, so a project run earlier (by `topopyscale run`, say) can be explored without running anything: `tc.Topoclass('config.yml').downscaled`. A file that is out of date is read with a warning. The names of earlier versions still work: `mp.toposub.ds_param` is `mp.terrain`, `mp.toposub.df_centroids` is `mp.points`, `mp.da_horizon` is `mp.horizons`, `mp.downscaled_pts` is `mp.downscaled`, and the maps of `mp.plot` use them.

### The steps one by one

`mp.run()` calls these methods, which can be called one by one, to look at the result of each step or to call them with other options:

```python
import pandas as pd
from TopoPyScale import topoclass as tc
from matplotlib import pyplot as plt

# ========= STEP 1 ==========
# Load Configuration
config_file = './config.yml'
mp = tc.Topoclass(config_file)
mp.get_era5()

# ======== STEP 2 ===========
# Compute parameters of the DEM (slope, aspect, sky view factor)
mp.compute_dem_param()
mp.extract_topo_param()

# ========= STEP 3 ==========
# compute horizon angles (the solar geometry is computed during the downscaling)
mp.compute_horizon()

# ========= STEP 4 ==========
# Perform the downscaling
mp.downscale_climate()

# ========= STEP 5 ==========
# explore the downscaled dataset. For instance the temperature difference between each point and the first one
(mp.downscaled_pts.t-mp.downscaled_pts.t.isel(point_name=0)).plot()
plt.show()

# ========= STEP 6 ==========
# Export output to desired format
mp.to_netcdf()
```

TopoClass will create a file structure in the project folder (see below). `TopoPyScale` assumes you have a DEM in GeoTiFF, and a set of climate data in netcdf (following ERA5 variable conventions). 
TopoPyScale can either segment the DEM using clustering (e.g. K-means), or use a list of predefined point coordinates in `pts_list.csv`. Make sure all parameters in `config.yml` are correct.
```
my_project/
    ├── inputs/
        ├── dem/ 
            ├── my_dem.tif
            └── pts_list.csv  (OPTIONAL: to downscale to specific points)
        └── climate/
            ├── PLEV*.nc
            └── SURF*.nc
    ├── outputs/
            ├── tmp/
    ├── pipeline.py (OPTIONAL: script for the downscaling instructions)
    └── config.yml
```

## Rerunning a project

Running the same script again reuses what is already computed. Each output records what it was made from: the settings of its step, its input files (DEM, mask, groups, csv of points, climate store) and the outputs of the steps before it. A step reuses its output when none of these changed, and recomputes it otherwise; the steps after it follow.

| Change | Recomputed |
|---|---|
| `dem.file` content | all steps |
| `sampling` (method, `n_clusters`, features, mask, groups, points csv) | clusters, horizons, downscaling |
| `dem.horizon_increments` | horizons, downscaling |
| `climate`, `toposcale`, `outputs.variables`, a climate store with other variables or grid, an earlier `project.start` | downscaling (and the points when a new target variable needs the sky view factor) |
| a later `project.end` | the new time steps of the downscaling |
| climate data written again by `get_era5()` (ERA5T days of a `realtime` project) | the time steps they cover |
| a later `project.start` or an earlier `project.end`, `project.cpu_cores`, `toposcale.point_block` / `time_block`, `physics_checks` | nothing |

`mp.status()` shows the state of each output before running anything:

```python
mp = tc.Topoclass('config.yml', overrides={'sampling.toposub.n_clusters': 60})
mp.status()
#                       file        state                       changes
# step
# dem_param      ds_param.nc   up to date
# sampling  df_centroids.pck  out of date   toposub.n_clusters: 30 -> 60
# horizons     da_horizon.nc  out of date              follows sampling
# downscaling      down.zarr  out of date              follows sampling
```

`mp.update()` changes the configuration of a project already created, for instance in a notebook:

```python
mp.update({'project.end': '2021-12-31'})        # or mp.update(project={'end': '2021-12-31'})
mp.compute_dem_param(); mp.extract_topo_param(); mp.compute_horizon()   # reused
mp.downscale_climate()                                                  # only the new time steps
```

The record is stored in the output itself (attribute `topopyscale_provenance`), so it follows the file when it is copied. Outputs written by TopoPyScale 1.1 and earlier have none: the DEM parameters and points are reused with a message (delete them to recompute), the downscaled store is recomputed once.

### Downscaling over time

The downscaled store also records, for each time step, whether it is computed, and from which write of the climate data: `get_era5()` stamps each time step of `ERA5.zarr` when it writes it with new values. A run then computes only the time steps of the project period that the store lacks, or whose climate data were written again since, and keeps the rest:

- **a longer period**: `project.end` a year later computes that year only. The store keeps its chunks along time, so that it grows without being rewritten.
- **daily updates** (`climate.era5.realtime: True`): each run fetches the current month again, and downscales the new day, plus any day that ERA5T revised. The days of the month that did not change keep their stamps and are not downscaled again.
- **a run stopped half way** resumes at the first block of time steps it did not finish (`toposcale.time_block`, one year by default).
- **a shorter period** is read from the store: `mp.downscaled` holds the time steps of the project period.

The results are the same, value for value, as those of the whole period computed at once. An earlier `project.start` recomputes the store, as a zarr store cannot grow backwards; so does any change of the settings of the downscaling. Climate stores converted from netcdf files (TopoPyScale 1.1, `fetch_era5.netcdf_to_zarr`) have no stamps: their values replaced in place are not seen, delete `outputs/downscaled/down.zarr` to recompute it after that.

## Plotting

TopoPyScale incudes a number of plotting tools. Some are wrapped in the `topoclass` object:
```python

# To plot cluster map in the case clustering was used
mp.toposub.plot_clusters_map()

# To plot sky view factor or any other variable
mp.toposub.plot_clusters_map(var='svf', cmap=plt.cm.viridis)

# to plot a map version of a toposub downscaled output
mp.plot.map_variable()
```

However, the basic plotting functions are defined within the file [`topo_plot.py`](./TopoPyScale.topo_plot.md). So after having ran the downscaling in spatial (`toposub`) mode, run the following:
```python
from TopoPyScale import topo_plot as plot
import matplotlib.pyplot as plt

# to plot one single timetep
plot.map_variable(mp.downscaled_pts, mp.toposub.ds_param, time_step=100, var='t_surface')
plt.show()

# to plot the mean air temperature across the entire timeseries
plot.map_variable(mp.downscaled_pts.t.mean(dim='time').to_dataset(), mp.toposub.ds_param)
plt.title('Mean Air Temperature')
plt.show()
```

## Comparison to Observations

`TopoPyScale` includes tools to fetch weather station observations from public databases:

- [WMO](https://cds.climate.copernicus.eu/cdsapp#!/dataset/insitu-observations-surface-land?tab=overview)
- Norwegian meteoroligical Institue [MetNO FROST API](https://frost.met.no/index.html)

These functions are available into `topo_obs.py`. `topo_compare.py` includes functions to estimate and also correct bias between downscaled and a reference timeseries. 
