<!-- markdownlint-disable -->

<a href="https://github.com/ArcticSnow/TopoPyScale/TopoPyScale/topoclass.py#L0"><img align="right" style="float:right;" src="https://img.shields.io/badge/-source-cccccc?style=flat-square"></a>

# <kbd>module</kbd> `TopoPyScale.topoclass`
Toposcale class definition 

S. Filhol, September 2021 

project/  config.ini 
    -> input/ 
        -> dem/ 
        -> climate/ 
    -> output/ 

**Global Variables**
---------------
- **STEPS**


---

<a href="https://github.com/ArcticSnow/TopoPyScale/TopoPyScale/topoclass.py#L71"><img align="right" style="float:right;" src="https://img.shields.io/badge/-source-cccccc?style=flat-square"></a>

## <kbd>class</kbd> `Topoclass`
A downscaling project: its configuration, and the steps from the DEM and ERA5 to the downscaled points. 

run() runs the steps (get_era5, compute_dem_param, extract_topo_param, compute_horizon, downscale_climate, export), each reusing its output when up to date (status()). Their outputs are mp.terrain (DEM parameters), mp.points (points or cluster centroids), mp.horizons and mp.downscaled, read from the outputs folder when first used. 



**Args:**
 
 - <b>`config_file`</b> (str, Path or dict):  config.yml, or the configuration as a dictionary 
 - <b>`overrides`</b> (dict):  values replacing those of the config, as dotted keys ({'sampling.toposub.n_clusters': 30})  or nested sections. Missing keys take the defaults of config_schema.SCHEMA, and the values are checked  (ConfigError lists every problem). 

<a href="https://github.com/ArcticSnow/TopoPyScale/TopoPyScale/topoclass.py#L87"><img align="right" style="float:right;" src="https://img.shields.io/badge/-source-cccccc?style=flat-square"></a>

### <kbd>method</kbd> `Topoclass.__init__`

```python
__init__(config_file, overrides=None)
```






---

#### <kbd>property</kbd> Topoclass.da_horizon

Horizon angles of the points (outputs/da_horizon.nc), (azimuth, point_name), in radians. 

---

#### <kbd>property</kbd> Topoclass.downscaled

Downscaled points (outputs/downscaled/down.zarr), (point_name, time), opened lazily. 

---

#### <kbd>property</kbd> Topoclass.downscaled_pts

Downscaled points (outputs/downscaled/down.zarr), (point_name, time), opened lazily. 

---

#### <kbd>property</kbd> Topoclass.horizons

Horizon angles of the points (outputs/da_horizon.nc), (azimuth, point_name), in radians. 

---

#### <kbd>property</kbd> Topoclass.needs

What the target variables of the project take (variables.from_config): the variables downscaled (those of outputs.variables, and those its exports need), the ERA5 fields, the DEM parameters, the horizons and the solar geometry. 

---

#### <kbd>property</kbd> Topoclass.points

Points of the project (outputs/df_centroids.pck): cluster centroids, points of a csv, or DEM cells. 

---

#### <kbd>property</kbd> Topoclass.terrain

DEM parameters (outputs/ds_param.nc): elevation, slope, aspect, svf, and the cluster maps. 



---

<a href="https://github.com/ArcticSnow/TopoPyScale/TopoPyScale/topoclass.py#L1586"><img align="right" style="float:right;" src="https://img.shields.io/badge/-source-cccccc?style=flat-square"></a>

### <kbd>method</kbd> `Topoclass.check_physics`

```python
check_physics(
    strict=False,
    snow_partition_method=None,
    fname='physics_checks.csv',
    points=None
)
```

Run physics-consistency checks on the downscaled outputs (see topo_checks.py) and save the report to csv. 



**Args:**
 
 - <b>`strict`</b> (bool or str):  False to only report; True or 'error' to raise on errors; 'warning' to raise on  warnings too 
 - <b>`snow_partition_method`</b> (str or list):  partition method(s) to probe, e.g. 'continuous' 
 - <b>`fname`</b> (str):  report file name, written to the outputs directory 
 - <b>`points`</b> (list):  optional subset of point_name to check 



**Returns:**
 
 - <b>`dataframe`</b>:  report with one row per check and variable 

---

<a href="https://github.com/ArcticSnow/TopoPyScale/TopoPyScale/topoclass.py#L369"><img align="right" style="float:right;" src="https://img.shields.io/badge/-source-cccccc?style=flat-square"></a>

### <kbd>method</kbd> `Topoclass.compute_dem_param`

```python
compute_dem_param()
```

Slope, aspect and sky view factor of the DEM, in outputs/ds_param.nc. The sky view factor, the slow one, is computed only if the project needs it (the target variables, see needs, or the clustering features). An existing file is reused if it was made from the same DEM, and recomputed otherwise (see status()). 

---

<a href="https://github.com/ArcticSnow/TopoPyScale/TopoPyScale/topoclass.py#L1319"><img align="right" style="float:right;" src="https://img.shields.io/badge/-source-cccccc?style=flat-square"></a>

### <kbd>method</kbd> `Topoclass.compute_horizon`

```python
compute_horizon()
```

Horizon angles of the points (df_centroids), every dem.horizon_increments degrees, along straight rays from each point (topo_param.compute_horizon_points). Saved to outputs/da_horizon.nc and as the columns hori_azi_<azimuth> of df_centroids. An existing horizon file is reused if it was made from the same DEM, points and increment (or, for a file of an earlier version, if it holds these points), and recomputed otherwise. 

---

<a href="https://github.com/ArcticSnow/TopoPyScale/TopoPyScale/topoclass.py#L1292"><img align="right" style="float:right;" src="https://img.shields.io/badge/-source-cccccc?style=flat-square"></a>

### <kbd>method</kbd> `Topoclass.compute_solar_geometry`

```python
compute_solar_geometry(save=None)
```

Solar geometry of the points for the project period, saved to outputs/ds_solar.nc (or loaded if the file exists) and kept as self.ds_solar. 

The downscaling does not need it: it computes the solar geometry of each block of points and time steps when it downscales the block. The file is only written when save is True or toposcale.save_solar_geometry is true, for plots and analysis; it holds (points x time steps) values and can be large. 



**Args:**
 
 - <b>`save`</b> (bool):  write (or load) the file. Default: toposcale.save_solar_geometry (false) 

---

<a href="https://github.com/ArcticSnow/TopoPyScale/TopoPyScale/topoclass.py#L1360"><img align="right" style="float:right;" src="https://img.shields.io/badge/-source-cccccc?style=flat-square"></a>

### <kbd>method</kbd> `Topoclass.downscale_climate`

```python
downscale_climate()
```

Downscale the climate forcing to the points, into the zarr store outputs/downscaled/<zarr_store> (topo_scale_zarr.ClimateDownscaler). 

The store is computed again when the points, horizons, DEM parameters, the variables or grid of the climate store, or the settings (climate and toposcale sections, outputs.variables) changed. Otherwise only the time steps of the project period that are not in the store yet (a later project.end), or whose climate data were written again since (ERA5T days fetched again by get_era5()), are computed: the rest of the store is kept. A run stopped half way resumes where it stopped. 

---

<a href="https://github.com/ArcticSnow/TopoPyScale/TopoPyScale/topoclass.py#L692"><img align="right" style="float:right;" src="https://img.shields.io/badge/-source-cccccc?style=flat-square"></a>

### <kbd>method</kbd> `Topoclass.export`

```python
export(name=None, force=False, **options)
```

Write exports of the downscaled points: one export (name, with the options of its to_*() method), or those of outputs.exports. An export is skipped when the files it wrote are there and were made from the same downscaled store with the same options (records in outputs/exports.json). 



**Args:**
 
 - <b>`name`</b> (str):  export to write (see topo_export.EXPORTS). Default: those of outputs.exports 
 - <b>`force`</b> (bool):  write even if up to date 
 - <b>`**options`</b>:  options of the export given by name 



**Example:**
 mp.export('cryogrid', precip_partition='continuous') 

---

<a href="https://github.com/ArcticSnow/TopoPyScale/TopoPyScale/topoclass.py#L803"><img align="right" style="float:right;" src="https://img.shields.io/badge/-source-cccccc?style=flat-square"></a>

### <kbd>method</kbd> `Topoclass.extract_pts_param`

```python
extract_pts_param(method='nearest', **kwargs)
```

Function to use a list point as input rather than cluster centroids from DEM segmentation (topo_sub.py/self.clustering_dem()). 



**Args:**
  df (dataFrame): 
 - <b>`method`</b> (str):  method of sampling 
 - <b>`**kwargs`</b>:  pd.read_csv() parameters 

**Returns:**
 

---

<a href="https://github.com/ArcticSnow/TopoPyScale/TopoPyScale/topoclass.py#L830"><img align="right" style="float:right;" src="https://img.shields.io/badge/-source-cccccc?style=flat-square"></a>

### <kbd>method</kbd> `Topoclass.extract_topo_cluster_param`

```python
extract_topo_cluster_param()
```

Function to segment a DEM in clusters and retain only the centroids of each cluster. 

:return: 



**TODO:**
 
- try to migrate most code of this function to topo_sub.py as a function itself segment_topo() 

---

<a href="https://github.com/ArcticSnow/TopoPyScale/TopoPyScale/topoclass.py#L1063"><img align="right" style="float:right;" src="https://img.shields.io/badge/-source-cccccc?style=flat-square"></a>

### <kbd>method</kbd> `Topoclass.extract_topo_param`

```python
extract_topo_param()
```

Points of the project (sampling.method): cluster centroids (toposub), points of a csv file (points) or all DEM cells (grid), with their DEM parameters, in outputs/df_centroids.pck. An existing file is reused if it was made with the same sampling settings, DEM parameters and input files, and recomputed otherwise. 

---

<a href="https://github.com/ArcticSnow/TopoPyScale/TopoPyScale/topoclass.py#L1676"><img align="right" style="float:right;" src="https://img.shields.io/badge/-source-cccccc?style=flat-square"></a>

### <kbd>method</kbd> `Topoclass.get_WMO_observations`

```python
get_WMO_observations()
```

Function to download and parse in-situ data from WMO database 

---

<a href="https://github.com/ArcticSnow/TopoPyScale/TopoPyScale/topoclass.py#L1617"><img align="right" style="float:right;" src="https://img.shields.io/badge/-source-cccccc?style=flat-square"></a>

### <kbd>method</kbd> `Topoclass.get_era5`

```python
get_era5()
```

Fetch the ERA5 of the project period and extent into the climate store (only what is missing). 

---

<a href="https://github.com/ArcticSnow/TopoPyScale/TopoPyScale/topoclass.py#L1623"><img align="right" style="float:right;" src="https://img.shields.io/badge/-source-cccccc?style=flat-square"></a>

### <kbd>method</kbd> `Topoclass.get_era5_snowmapper`

```python
get_era5_snowmapper(surf_plev, lastday)
```

Funtion to call fetching of ERA5 data 

**TODO:**
 
- merge monthly data into one file (cdo?)- this creates massive slow down! 

---

<a href="https://github.com/ArcticSnow/TopoPyScale/TopoPyScale/topoclass.py#L1672"><img align="right" style="float:right;" src="https://img.shields.io/badge/-source-cccccc?style=flat-square"></a>

### <kbd>method</kbd> `Topoclass.get_ifs_forecast`

```python
get_ifs_forecast()
```





---

<a href="https://github.com/ArcticSnow/TopoPyScale/TopoPyScale/topoclass.py#L1662"><img align="right" style="float:right;" src="https://img.shields.io/badge/-source-cccccc?style=flat-square"></a>

### <kbd>method</kbd> `Topoclass.get_lastday`

```python
get_lastday()
```





---

<a href="https://github.com/ArcticSnow/TopoPyScale/TopoPyScale/topoclass.py#L310"><img align="right" style="float:right;" src="https://img.shields.io/badge/-source-cccccc?style=flat-square"></a>

### <kbd>method</kbd> `Topoclass.load_project`

```python
load_project()
```

Read the outputs of a project already run: DEM parameters, points, horizons, downscaled points (and the solar geometry if saved). They are also read when first used (mp.terrain, mp.points, mp.horizons, mp.downscaled), so this is only needed to read them all at once. 

---

<a href="https://github.com/ArcticSnow/TopoPyScale/TopoPyScale/topoclass.py#L1115"><img align="right" style="float:right;" src="https://img.shields.io/badge/-source-cccccc?style=flat-square"></a>

### <kbd>method</kbd> `Topoclass.memberships`

```python
memberships(exponent=None, neighbours=None)
```

Fuzzy membership of the DEM cells to the clusters (topo_sub.fuzzy_memberships): for each cell, the point_ind of its nearest clusters in the feature space of the clustering, and weights summing to 1. Kept in outputs/memberships.nc, computed again when the clusters, the features, the exponent or the number of neighbours change; never part of the clusters, so changing them recomputes nothing else. 



**Args:**
 
 - <b>`exponent`</b> (float):  fuzzy exponent M > 1. Default sampling.toposub.fuzzy_exponent (1.4) 
 - <b>`neighbours`</b> (int):  clusters per cell. Default sampling.toposub.fuzzy_neighbours (8) 



**Returns:**
 
 - <b>`dataset`</b>:  member_ind and member_weight (y, x, neighbour) 

---

<a href="https://github.com/ArcticSnow/TopoPyScale/TopoPyScale/topoclass.py#L1669"><img align="right" style="float:right;" src="https://img.shields.io/badge/-source-cccccc?style=flat-square"></a>

### <kbd>method</kbd> `Topoclass.remap_netcdf`

```python
remap_netcdf(filepath, file_type)
```





---

<a href="https://github.com/ArcticSnow/TopoPyScale/TopoPyScale/topoclass.py#L629"><img align="right" style="float:right;" src="https://img.shields.io/badge/-source-cccccc?style=flat-square"></a>

### <kbd>method</kbd> `Topoclass.report`

```python
report(path=None, points=None, max_values=3000000)
```

Write the report of the project in one HTML file, outputs/report.html: a map of the points coloured by a terrain parameter, an extra layer or a downscaled variable (over the period, by date, or by hour of the day), the series and diurnal cycle of each point against the domain mean, the table of the points, the state of the outputs, the physics checks, the exports and the configuration. It opens in a browser without a server or a network. It shows the outputs that exist, from any step on. mp.run() writes it at the end (outputs.report). See topo_report.py. 



**Args:**
 
 - <b>`path`</b> (str):  file. Default outputs/report.html 
 - <b>`points`</b> (list):  names of points whose daily series are embedded when the maps over time are coarser  (long periods, many points). Others are chosen over the range of elevations 
 - <b>`max_values`</b> (int):  values of the maps over time (points x steps x variables): the size of the file 



**Returns:**
 
 - <b>`Path`</b>:  the report 

---

<a href="https://github.com/ArcticSnow/TopoPyScale/TopoPyScale/topoclass.py#L587"><img align="right" style="float:right;" src="https://img.shields.io/badge/-source-cccccc?style=flat-square"></a>

### <kbd>method</kbd> `Topoclass.run`

```python
run(until='exports', rerun_from=None)
```

Run the steps of the project in order: climate (get_era5), dem_param, sampling, horizons, downscaling and exports (outputs.exports). Each step reuses its output when it is up to date (see status()), so running again after a change recomputes only what the change affects. 



**Args:**
 
 - <b>`until`</b> (str):  last step to run. Default: exports 
 - <b>`rerun_from`</b> (str):  recompute this step and the steps after it even if they are up to date 



**Returns:**
 
 - <b>`dataframe`</b>:  status() after the run 



**Example:**
 mp = Topoclass('config.yml') mp.run()                         # or, from a terminal: topopyscale run mp.run(until='sampling')         # look at the clusters before downscaling (outputs/report.html) 

---

<a href="https://github.com/ArcticSnow/TopoPyScale/TopoPyScale/topoclass.py#L773"><img align="right" style="float:right;" src="https://img.shields.io/badge/-source-cccccc?style=flat-square"></a>

### <kbd>method</kbd> `Topoclass.search_optimum_number_of_clusters`

```python
search_optimum_number_of_clusters(
    cluster_range=array([100, 300, 500, 700, 900]),
    scaler_type=StandardScaler(),
    plot=True
)
```

Function to test what would be an appropriate number of clusters 

**Args:**
 
 - <b>`cluster_range`</b> (int array):  numpy array or list of number of clusters to compute scores. 



**Returns:**
 

---

<a href="https://github.com/ArcticSnow/TopoPyScale/TopoPyScale/topoclass.py#L554"><img align="right" style="float:right;" src="https://img.shields.io/badge/-source-cccccc?style=flat-square"></a>

### <kbd>method</kbd> `Topoclass.status`

```python
status()
```

State of the outputs of each step: up to date, out of date (with what changed), missing, or made by an earlier version. 

A step after one that is missing or out of date is out of date too: it is recomputed after it, unless the new output of the step before gives it the same inputs. 

Horizons are 'not needed' when no target variable needs the shortwave. 



**Returns:**
 
 - <b>`dataframe`</b>:  one row per step (dem_param, sampling, horizons, downscaling): file, state, changes, and the 
 - <b>`TopoPyScale that made the output (made with`</b>:  version, and git commit if it came from git) 

---

<a href="https://github.com/ArcticSnow/TopoPyScale/TopoPyScale/topoclass.py#L1758"><img align="right" style="float:right;" src="https://img.shields.io/badge/-source-cccccc?style=flat-square"></a>

### <kbd>method</kbd> `Topoclass.to_crocus`

```python
to_crocus(fname_format='CROCUS_pt_*.nc', scale_precip=1)
```

function to export toposcale output to crocus format .nc. This functions saves one file per point_name 



**Args:**
 
 - <b>`fout_format`</b> (str):  filename format. point_name is inserted where * is 
 - <b>`scale_precip`</b> (float):  scaling factor to apply on precipitation. Default is 1 

---

<a href="https://github.com/ArcticSnow/TopoPyScale/TopoPyScale/topoclass.py#L1726"><img align="right" style="float:right;" src="https://img.shields.io/badge/-source-cccccc?style=flat-square"></a>

### <kbd>method</kbd> `Topoclass.to_cryogrid`

```python
to_cryogrid(fname_format='Cryogrid_pt_*.nc', precip_partition='continuous')
```

wrapper function to export toposcale output to cryosgrid format from TopoClass 



**Args:**
 
 - <b>`fname_format`</b> (str):  filename format. point_name is inserted where * is 

---

<a href="https://github.com/ArcticSnow/TopoPyScale/TopoPyScale/topoclass.py#L1752"><img align="right" style="float:right;" src="https://img.shields.io/badge/-source-cccccc?style=flat-square"></a>

### <kbd>method</kbd> `Topoclass.to_fsm`

```python
to_fsm(fname_format='FSM_pt_*.txt')
```

function to export toposcale output to FSM format, one file per point, written by CPU_cores processes 

---

<a href="https://github.com/ArcticSnow/TopoPyScale/TopoPyScale/topoclass.py#L1834"><img align="right" style="float:right;" src="https://img.shields.io/badge/-source-cccccc?style=flat-square"></a>

### <kbd>method</kbd> `Topoclass.to_geotop`

```python
to_geotop(fname_format='meteo_*.txt')
```

function to export toposcale output to FSM format 

---

<a href="https://github.com/ArcticSnow/TopoPyScale/TopoPyScale/topoclass.py#L1159"><img align="right" style="float:right;" src="https://img.shields.io/badge/-source-cccccc?style=flat-square"></a>

### <kbd>method</kbd> `Topoclass.to_grid`

```python
to_grid(data, mapping=None)
```

Values of the clusters on the DEM grid: crisp, each cell takes the value of its cluster, or fuzzy, the weighted mean of its nearest clusters (memberships()), as sampling.toposub.mapping says or mapping. 



**Args:**
 
 - <b>`data`</b>:  values of the points: a DataArray with a point_name dimension (other dimensions are kept, e.g. a  few time steps), a pandas Series indexed by point name, or the name of a variable of the downscaled  store (its mean over the period) 
 - <b>`mapping`</b> (str):  'crisp' or 'fuzzy'. Default sampling.toposub.mapping 



**Returns:**
 
 - <b>`DataArray`</b>:  (other dimensions, y, x), NaN outside the clustered cells 



**Example:**
 

```python
mp.to_grid('t')                                             # mean air temperature
mp.to_grid(mp.downscaled.SW.sel(time='2018-11-10 12:00'))   # shortwave at noon
mp.to_grid(mp.downscaled.tp.sum('time'), mapping='crisp')   # total precipitation, cluster by cluster
``` 

---

<a href="https://github.com/ArcticSnow/TopoPyScale/TopoPyScale/topoclass.py#L1840"><img align="right" style="float:right;" src="https://img.shields.io/badge/-source-cccccc?style=flat-square"></a>

### <kbd>method</kbd> `Topoclass.to_musa`

```python
to_musa(
    layout='grid',
    path=None,
    bbox=None,
    stride=1,
    cell_mask=None,
    start=None,
    end=None
)
```

function to export TopoPyScale output as forcing for MuSA MuSA: https://github.com/ealonsogzl/MuSA 

Writes daily forcing files, mask.nc, and DEM.nc ('grid') or points_meta.csv ('points') to path. See topo_export.to_musa() for the layouts, files, units and the matching MuSA config.py settings. 



**Args:**
 
 - <b>`layout`</b> (str):  'grid' (default): one MuSA cell per DEM cell, var(time, northing, easting) on the DEM grid,  each cell with the forcing of its TopoSUB cluster. Needs the toposub sampling method. 
 - <b>`'points'`</b>:  one MuSA cell per point or cluster, var(time, y, x) with y = point id and x = [0]. 
 - <b>`path`</b> (str):  output folder. Default: outputs/musa_<layout> 
 - <b>`bbox`</b> (list):  [xmin, xmax, ymin, ymax] in DEM coordinates, to crop the DEM for layout 'grid' 
 - <b>`stride`</b> (int):  keep every stride-th DEM cell for layout 'grid' 
 - <b>`cell_mask`</b> (array):  boolean (y, x) array of the DEM cells to simulate for layout 'grid' 
 - <b>`start`</b> (str):  first timestep to export. Default: first downscaled timestep 
 - <b>`end`</b> (str):  last timestep to export. Default: last downscaled timestep 



**Returns:**
 
 - <b>`dict`</b>:  grid shape, number of cells to simulate, and date_ini, date_end and dt for MuSA's config.py 

---

<a href="https://github.com/ArcticSnow/TopoPyScale/TopoPyScale/topoclass.py#L1812"><img align="right" style="float:right;" src="https://img.shields.io/badge/-source-cccccc?style=flat-square"></a>

### <kbd>method</kbd> `Topoclass.to_netcdf`

```python
to_netcdf(file_out='output.nc', variables=None)
```

function to export toposcale output to one single generic netcdf format, compressed 



**Args:**
 
 - <b>`file_out`</b> (str):  name of export file 
 - <b>`variables`</b> (list str):  list of variable to export. Default exports all variables 

---

<a href="https://github.com/ArcticSnow/TopoPyScale/TopoPyScale/topoclass.py#L1799"><img align="right" style="float:right;" src="https://img.shields.io/badge/-source-cccccc?style=flat-square"></a>

### <kbd>method</kbd> `Topoclass.to_snowmodel`

```python
to_snowmodel(fname_format='Snowmodel_stn_*.csv')
```

function to export toposcale output to snowmodel format .ascii, for single station standard 

 fout_format: str, filename format. point_name is inserted where * is 

---

<a href="https://github.com/ArcticSnow/TopoPyScale/TopoPyScale/topoclass.py#L1828"><img align="right" style="float:right;" src="https://img.shields.io/badge/-source-cccccc?style=flat-square"></a>

### <kbd>method</kbd> `Topoclass.to_snowpack`

```python
to_snowpack(fname_format='smet_pt_*.smet')
```

function to export toposcale output to FSM format 

---

<a href="https://github.com/ArcticSnow/TopoPyScale/TopoPyScale/topoclass.py#L1774"><img align="right" style="float:right;" src="https://img.shields.io/badge/-source-cccccc?style=flat-square"></a>

### <kbd>method</kbd> `Topoclass.to_surfex`

```python
to_surfex(
    fname_format='FORCING*.nc',
    scale_precip=1,
    year_start=None,
    year_end=None
)
```

function to export toposcale output to surfex format .nc. This functions saves one file per point_name 



**Args:**
 
 - <b>`fout_format`</b> (str):  filename format. point_name is inserted where * is 
 - <b>`scale_precip`</b> (float):  scaling factor to apply on precipitation. Default is 1 

---

<a href="https://github.com/ArcticSnow/TopoPyScale/TopoPyScale/topoclass.py#L1666"><img align="right" style="float:right;" src="https://img.shields.io/badge/-source-cccccc?style=flat-square"></a>

### <kbd>method</kbd> `Topoclass.unzip_file`

```python
unzip_file(filepath)
```





---

<a href="https://github.com/ArcticSnow/TopoPyScale/TopoPyScale/topoclass.py#L96"><img align="right" style="float:right;" src="https://img.shields.io/badge/-source-cccccc?style=flat-square"></a>

### <kbd>method</kbd> `Topoclass.update`

```python
update(overrides=None, **sections)
```

Change the configuration of the project. The steps run after it reuse the outputs that the change does not affect, and recompute the others (see status()). 



**Args:**
 
 - <b>`overrides`</b> (dict):  values to change, as dotted keys ({'sampling.toposub.n_clusters': 30}) or nested  sections 
 - <b>`**sections`</b>:  sections to change, e.g. sampling={'toposub': {'n_clusters': 30}} 



**Example:**
 mp.update({'project.end': '2021-12-31'}) mp.status()          # which outputs the change makes out of date mp.downscale_climate() 


---

<a href="https://github.com/ArcticSnow/TopoPyScale/TopoPyScale/topoclass.py#L1888"><img align="right" style="float:right;" src="https://img.shields.io/badge/-source-cccccc?style=flat-square"></a>

## <kbd>class</kbd> `Plotting`
Maps of a project (mp.plot): its DEM parameters (ds_param, mp.terrain) and downscaled points (ds_down, mp.downscaled), read from the project. 

<a href="https://github.com/ArcticSnow/TopoPyScale/TopoPyScale/topoclass.py#L1894"><img align="right" style="float:right;" src="https://img.shields.io/badge/-source-cccccc?style=flat-square"></a>

### <kbd>method</kbd> `Plotting.__init__`

```python
__init__(project=None, ds_param=None, ds_down=None)
```






---

#### <kbd>property</kbd> Plotting.ds_down





---

#### <kbd>property</kbd> Plotting.ds_param







---

<a href="https://github.com/ArcticSnow/TopoPyScale/TopoPyScale/topoclass.py#L1954"><img align="right" style="float:right;" src="https://img.shields.io/badge/-source-cccccc?style=flat-square"></a>

### <kbd>method</kbd> `Plotting.horizon`

```python
horizon()
```





---

<a href="https://github.com/ArcticSnow/TopoPyScale/TopoPyScale/topoclass.py#L1936"><img align="right" style="float:right;" src="https://img.shields.io/badge/-source-cccccc?style=flat-square"></a>

### <kbd>method</kbd> `Plotting.map_center_clusters`

```python
map_center_clusters(
    background_var='elevation',
    cmap=<matplotlib.colors.ListedColormap object at 0x7f12b41a4b50>,
    hillshade=True,
    **kwargs
)
```





---

<a href="https://github.com/ArcticSnow/TopoPyScale/TopoPyScale/topoclass.py#L1943"><img align="right" style="float:right;" src="https://img.shields.io/badge/-source-cccccc?style=flat-square"></a>

### <kbd>method</kbd> `Plotting.map_clusters`

```python
map_clusters(**kwargs)
```





---

<a href="https://github.com/ArcticSnow/TopoPyScale/TopoPyScale/topoclass.py#L1929"><img align="right" style="float:right;" src="https://img.shields.io/badge/-source-cccccc?style=flat-square"></a>

### <kbd>method</kbd> `Plotting.map_terrain`

```python
map_terrain(var='elevation', hillshade=True, **kwargs)
```





---

<a href="https://github.com/ArcticSnow/TopoPyScale/TopoPyScale/topoclass.py#L1912"><img align="right" style="float:right;" src="https://img.shields.io/badge/-source-cccccc?style=flat-square"></a>

### <kbd>method</kbd> `Plotting.map_variable`

```python
map_variable(
    var='t',
    time_step=1,
    time=None,
    cmap=<matplotlib.colors.LinearSegmentedColormap object at 0x7f12b41ae210>,
    hillshade=True,
    **kwargs
)
```





---

<a href="https://github.com/ArcticSnow/TopoPyScale/TopoPyScale/topoclass.py#L1951"><img align="right" style="float:right;" src="https://img.shields.io/badge/-source-cccccc?style=flat-square"></a>

### <kbd>method</kbd> `Plotting.solar_geom`

```python
solar_geom()
```





---

<a href="https://github.com/ArcticSnow/TopoPyScale/TopoPyScale/topoclass.py#L1948"><img align="right" style="float:right;" src="https://img.shields.io/badge/-source-cccccc?style=flat-square"></a>

### <kbd>method</kbd> `Plotting.timeseries`

```python
timeseries()
```






