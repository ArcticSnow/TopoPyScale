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



---

<a href="https://github.com/ArcticSnow/TopoPyScale/TopoPyScale/topoclass.py#L51"><img align="right" style="float:right;" src="https://img.shields.io/badge/-source-cccccc?style=flat-square"></a>

## <kbd>class</kbd> `Topoclass`
A downscaling project: its configuration, and the steps from the DEM and ERA5 to the downscaled points. 



**Args:**
 
 - <b>`config_file`</b> (str, Path or dict):  config.yml, or the configuration as a dictionary 
 - <b>`overrides`</b> (dict):  values replacing those of the config, as dotted keys ({'sampling.toposub.n_clusters': 30})  or nested sections. Missing keys take the defaults of config_schema.SCHEMA, and the values are checked  (ConfigError lists every problem). 

<a href="https://github.com/ArcticSnow/TopoPyScale/TopoPyScale/topoclass.py#L62"><img align="right" style="float:right;" src="https://img.shields.io/badge/-source-cccccc?style=flat-square"></a>

### <kbd>method</kbd> `Topoclass.__init__`

```python
__init__(config_file, overrides=None)
```








---

<a href="https://github.com/ArcticSnow/TopoPyScale/TopoPyScale/topoclass.py#L916"><img align="right" style="float:right;" src="https://img.shields.io/badge/-source-cccccc?style=flat-square"></a>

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

<a href="https://github.com/ArcticSnow/TopoPyScale/TopoPyScale/topoclass.py#L260"><img align="right" style="float:right;" src="https://img.shields.io/badge/-source-cccccc?style=flat-square"></a>

### <kbd>method</kbd> `Topoclass.compute_dem_param`

```python
compute_dem_param()
```

Slope, aspect and sky view factor of the DEM, in outputs/ds_param.nc. An existing file is reused if it was made from the same DEM, and recomputed otherwise (see status()). 

---

<a href="https://github.com/ArcticSnow/TopoPyScale/TopoPyScale/topoclass.py#L771"><img align="right" style="float:right;" src="https://img.shields.io/badge/-source-cccccc?style=flat-square"></a>

### <kbd>method</kbd> `Topoclass.compute_horizon`

```python
compute_horizon()
```

Horizon angles of the points (df_centroids), every dem.horizon_increments degrees, along straight rays from each point (topo_param.compute_horizon_points). Saved to outputs/da_horizon.nc and as the columns hori_azi_<azimuth> of df_centroids. An existing horizon file is reused if it was made from the same DEM, points and increment (or, for a file of an earlier version, if it holds these points), and recomputed otherwise. 

---

<a href="https://github.com/ArcticSnow/TopoPyScale/TopoPyScale/topoclass.py#L744"><img align="right" style="float:right;" src="https://img.shields.io/badge/-source-cccccc?style=flat-square"></a>

### <kbd>method</kbd> `Topoclass.compute_solar_geometry`

```python
compute_solar_geometry(save=None)
```

Solar geometry of the points for the project period, saved to outputs/ds_solar.nc (or loaded if the file exists) and kept as self.ds_solar. 

The downscaling does not need it: it computes the solar geometry of each block of points and time steps when it downscales the block. The file is only written when save is True or toposcale.save_solar_geometry is true, for plots and analysis; it holds (points x time steps) values and can be large. 



**Args:**
 
 - <b>`save`</b> (bool):  write (or load) the file. Default: toposcale.save_solar_geometry (false) 

---

<a href="https://github.com/ArcticSnow/TopoPyScale/TopoPyScale/topoclass.py#L807"><img align="right" style="float:right;" src="https://img.shields.io/badge/-source-cccccc?style=flat-square"></a>

### <kbd>method</kbd> `Topoclass.downscale_climate`

```python
downscale_climate()
```

Downscale the climate forcing to the points, into the zarr store outputs/downscaled/<zarr_store> (topo_scale_zarr.ClimateDownscaler). An existing store is reused if it was made from the same points, horizons, climate store and settings (project period, climate and toposcale sections, outputs.variables), and recomputed otherwise. 

---

<a href="https://github.com/ArcticSnow/TopoPyScale/TopoPyScale/topoclass.py#L440"><img align="right" style="float:right;" src="https://img.shields.io/badge/-source-cccccc?style=flat-square"></a>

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

<a href="https://github.com/ArcticSnow/TopoPyScale/TopoPyScale/topoclass.py#L467"><img align="right" style="float:right;" src="https://img.shields.io/badge/-source-cccccc?style=flat-square"></a>

### <kbd>method</kbd> `Topoclass.extract_topo_cluster_param`

```python
extract_topo_cluster_param()
```

Function to segment a DEM in clusters and retain only the centroids of each cluster. 

:return: 



**TODO:**
 
- try to migrate most code of this function to topo_sub.py as a function itself segment_topo() 

---

<a href="https://github.com/ArcticSnow/TopoPyScale/TopoPyScale/topoclass.py#L670"><img align="right" style="float:right;" src="https://img.shields.io/badge/-source-cccccc?style=flat-square"></a>

### <kbd>method</kbd> `Topoclass.extract_topo_param`

```python
extract_topo_param()
```

Points of the project (sampling.method): cluster centroids (toposub), points of a csv file (points) or all DEM cells (grid), with their DEM parameters, in outputs/df_centroids.pck. An existing file is reused if it was made with the same sampling settings, DEM parameters and input files, and recomputed otherwise. 

---

<a href="https://github.com/ArcticSnow/TopoPyScale/TopoPyScale/topoclass.py#L1004"><img align="right" style="float:right;" src="https://img.shields.io/badge/-source-cccccc?style=flat-square"></a>

### <kbd>method</kbd> `Topoclass.get_WMO_observations`

```python
get_WMO_observations()
```

Function to download and parse in-situ data from WMO database 

---

<a href="https://github.com/ArcticSnow/TopoPyScale/TopoPyScale/topoclass.py#L947"><img align="right" style="float:right;" src="https://img.shields.io/badge/-source-cccccc?style=flat-square"></a>

### <kbd>method</kbd> `Topoclass.get_era5`

```python
get_era5()
```





---

<a href="https://github.com/ArcticSnow/TopoPyScale/TopoPyScale/topoclass.py#L952"><img align="right" style="float:right;" src="https://img.shields.io/badge/-source-cccccc?style=flat-square"></a>

### <kbd>method</kbd> `Topoclass.get_era5_snowmapper`

```python
get_era5_snowmapper(surf_plev, lastday)
```

Funtion to call fetching of ERA5 data 

**TODO:**
 
- merge monthly data into one file (cdo?)- this creates massive slow down! 

---

<a href="https://github.com/ArcticSnow/TopoPyScale/TopoPyScale/topoclass.py#L1000"><img align="right" style="float:right;" src="https://img.shields.io/badge/-source-cccccc?style=flat-square"></a>

### <kbd>method</kbd> `Topoclass.get_ifs_forecast`

```python
get_ifs_forecast()
```





---

<a href="https://github.com/ArcticSnow/TopoPyScale/TopoPyScale/topoclass.py#L990"><img align="right" style="float:right;" src="https://img.shields.io/badge/-source-cccccc?style=flat-square"></a>

### <kbd>method</kbd> `Topoclass.get_lastday`

```python
get_lastday()
```





---

<a href="https://github.com/ArcticSnow/TopoPyScale/TopoPyScale/topoclass.py#L201"><img align="right" style="float:right;" src="https://img.shields.io/badge/-source-cccccc?style=flat-square"></a>

### <kbd>method</kbd> `Topoclass.load_project`

```python
load_project()
```

Function to load pre-existing TopoPyScale project saved in files 

---

<a href="https://github.com/ArcticSnow/TopoPyScale/TopoPyScale/topoclass.py#L997"><img align="right" style="float:right;" src="https://img.shields.io/badge/-source-cccccc?style=flat-square"></a>

### <kbd>method</kbd> `Topoclass.remap_netcdf`

```python
remap_netcdf(filepath, file_type)
```





---

<a href="https://github.com/ArcticSnow/TopoPyScale/TopoPyScale/topoclass.py#L410"><img align="right" style="float:right;" src="https://img.shields.io/badge/-source-cccccc?style=flat-square"></a>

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

<a href="https://github.com/ArcticSnow/TopoPyScale/TopoPyScale/topoclass.py#L380"><img align="right" style="float:right;" src="https://img.shields.io/badge/-source-cccccc?style=flat-square"></a>

### <kbd>method</kbd> `Topoclass.status`

```python
status()
```

State of the outputs of each step: up to date, out of date (with what changed), missing, or made by an earlier version. 

A step after one that is missing or out of date is out of date too: it is recomputed after it, unless the new output of the step before gives it the same inputs. 



**Returns:**
 
 - <b>`dataframe`</b>:  one row per step (dem_param, sampling, horizons, downscaling): file, state, changes 

---

<a href="https://github.com/ArcticSnow/TopoPyScale/TopoPyScale/topoclass.py#L1086"><img align="right" style="float:right;" src="https://img.shields.io/badge/-source-cccccc?style=flat-square"></a>

### <kbd>method</kbd> `Topoclass.to_crocus`

```python
to_crocus(fname_format='CROCUS_pt_*.nc', scale_precip=1)
```

function to export toposcale output to crocus format .nc. This functions saves one file per point_name 



**Args:**
 
 - <b>`fout_format`</b> (str):  filename format. point_name is inserted where * is 
 - <b>`scale_precip`</b> (float):  scaling factor to apply on precipitation. Default is 1 

---

<a href="https://github.com/ArcticSnow/TopoPyScale/TopoPyScale/topoclass.py#L1054"><img align="right" style="float:right;" src="https://img.shields.io/badge/-source-cccccc?style=flat-square"></a>

### <kbd>method</kbd> `Topoclass.to_cryogrid`

```python
to_cryogrid(fname_format='Cryogrid_pt_*.nc', precip_partition='continuous')
```

wrapper function to export toposcale output to cryosgrid format from TopoClass 



**Args:**
 
 - <b>`fname_format`</b> (str):  filename format. point_name is inserted where * is 

---

<a href="https://github.com/ArcticSnow/TopoPyScale/TopoPyScale/topoclass.py#L1080"><img align="right" style="float:right;" src="https://img.shields.io/badge/-source-cccccc?style=flat-square"></a>

### <kbd>method</kbd> `Topoclass.to_fsm`

```python
to_fsm(fname_format='FSM_pt_*.txt')
```

function to export toposcale output to FSM format, one file per point, written by CPU_cores processes 

---

<a href="https://github.com/ArcticSnow/TopoPyScale/TopoPyScale/topoclass.py#L1165"><img align="right" style="float:right;" src="https://img.shields.io/badge/-source-cccccc?style=flat-square"></a>

### <kbd>method</kbd> `Topoclass.to_geotop`

```python
to_geotop(fname_format='meteo_*.txt')
```

function to export toposcale output to FSM format 

---

<a href="https://github.com/ArcticSnow/TopoPyScale/TopoPyScale/topoclass.py#L1171"><img align="right" style="float:right;" src="https://img.shields.io/badge/-source-cccccc?style=flat-square"></a>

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

<a href="https://github.com/ArcticSnow/TopoPyScale/TopoPyScale/topoclass.py#L1140"><img align="right" style="float:right;" src="https://img.shields.io/badge/-source-cccccc?style=flat-square"></a>

### <kbd>method</kbd> `Topoclass.to_netcdf`

```python
to_netcdf(file_out='output.nc', variables=None)
```

function to export toposcale output to one single generic netcdf format, compressed 



**Args:**
 
 - <b>`file_out`</b> (str):  name of export file 
 - <b>`variables`</b> (list str):  list of variable to export. Default exports all variables 

---

<a href="https://github.com/ArcticSnow/TopoPyScale/TopoPyScale/topoclass.py#L1127"><img align="right" style="float:right;" src="https://img.shields.io/badge/-source-cccccc?style=flat-square"></a>

### <kbd>method</kbd> `Topoclass.to_snowmodel`

```python
to_snowmodel(fname_format='Snowmodel_stn_*.csv')
```

function to export toposcale output to snowmodel format .ascii, for single station standard 

 fout_format: str, filename format. point_name is inserted where * is 

---

<a href="https://github.com/ArcticSnow/TopoPyScale/TopoPyScale/topoclass.py#L1159"><img align="right" style="float:right;" src="https://img.shields.io/badge/-source-cccccc?style=flat-square"></a>

### <kbd>method</kbd> `Topoclass.to_snowpack`

```python
to_snowpack(fname_format='smet_pt_*.smet')
```

function to export toposcale output to FSM format 

---

<a href="https://github.com/ArcticSnow/TopoPyScale/TopoPyScale/topoclass.py#L1102"><img align="right" style="float:right;" src="https://img.shields.io/badge/-source-cccccc?style=flat-square"></a>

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

<a href="https://github.com/ArcticSnow/TopoPyScale/TopoPyScale/topoclass.py#L994"><img align="right" style="float:right;" src="https://img.shields.io/badge/-source-cccccc?style=flat-square"></a>

### <kbd>method</kbd> `Topoclass.unzip_file`

```python
unzip_file(filepath)
```





---

<a href="https://github.com/ArcticSnow/TopoPyScale/TopoPyScale/topoclass.py#L71"><img align="right" style="float:right;" src="https://img.shields.io/badge/-source-cccccc?style=flat-square"></a>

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

<a href="https://github.com/ArcticSnow/TopoPyScale/TopoPyScale/topoclass.py#L1219"><img align="right" style="float:right;" src="https://img.shields.io/badge/-source-cccccc?style=flat-square"></a>

## <kbd>class</kbd> `Plotting`
Sub-Class with plotting functions for topoclass object 




---

<a href="https://github.com/ArcticSnow/TopoPyScale/TopoPyScale/topoclass.py#L1270"><img align="right" style="float:right;" src="https://img.shields.io/badge/-source-cccccc?style=flat-square"></a>

### <kbd>method</kbd> `Plotting.horizon`

```python
horizon()
```





---

<a href="https://github.com/ArcticSnow/TopoPyScale/TopoPyScale/topoclass.py#L1252"><img align="right" style="float:right;" src="https://img.shields.io/badge/-source-cccccc?style=flat-square"></a>

### <kbd>method</kbd> `Plotting.map_center_clusters`

```python
map_center_clusters(
    background_var='elevation',
    cmap=<matplotlib.colors.ListedColormap object at 0x7f85edd39910>,
    hillshade=True,
    **kwargs
)
```





---

<a href="https://github.com/ArcticSnow/TopoPyScale/TopoPyScale/topoclass.py#L1259"><img align="right" style="float:right;" src="https://img.shields.io/badge/-source-cccccc?style=flat-square"></a>

### <kbd>method</kbd> `Plotting.map_clusters`

```python
map_clusters(**kwargs)
```





---

<a href="https://github.com/ArcticSnow/TopoPyScale/TopoPyScale/topoclass.py#L1245"><img align="right" style="float:right;" src="https://img.shields.io/badge/-source-cccccc?style=flat-square"></a>

### <kbd>method</kbd> `Plotting.map_terrain`

```python
map_terrain(var='elevation', hillshade=True, **kwargs)
```





---

<a href="https://github.com/ArcticSnow/TopoPyScale/TopoPyScale/topoclass.py#L1228"><img align="right" style="float:right;" src="https://img.shields.io/badge/-source-cccccc?style=flat-square"></a>

### <kbd>method</kbd> `Plotting.map_variable`

```python
map_variable(
    var='t',
    time_step=1,
    time=None,
    cmap=<matplotlib.colors.LinearSegmentedColormap object at 0x7f85ed939550>,
    hillshade=True,
    **kwargs
)
```





---

<a href="https://github.com/ArcticSnow/TopoPyScale/TopoPyScale/topoclass.py#L1267"><img align="right" style="float:right;" src="https://img.shields.io/badge/-source-cccccc?style=flat-square"></a>

### <kbd>method</kbd> `Plotting.solar_geom`

```python
solar_geom()
```





---

<a href="https://github.com/ArcticSnow/TopoPyScale/TopoPyScale/topoclass.py#L1264"><img align="right" style="float:right;" src="https://img.shields.io/badge/-source-cccccc?style=flat-square"></a>

### <kbd>method</kbd> `Plotting.timeseries`

```python
timeseries()
```








---

_This file was automatically generated via [lazydocs](https://github.com/ml-tooling/lazydocs)._
