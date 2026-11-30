<!-- markdownlint-disable -->

<a href="https://github.com/ArcticSnow/TopoPyScale/TopoPyScale/dem_layers.py#L0"><img align="right" style="float:right;" src="https://img.shields.io/badge/-source-cccccc?style=flat-square"></a>

# <kbd>module</kbd> `TopoPyScale.dem_layers`
Extra layers of the DEM stack (dem.layers): rasters from other sources, such as land cover, glacier outlines, canopy height or soil type, put on the grid of the DEM in outputs/ds_param.nc next to elevation, slope, aspect and sky view factor. 

 dem:  layers:  landcover: {file: inputs/dem/worldcover.tif, kind: categorical, classes: {10: tree cover, 80: water}}  canopy:    {file: inputs/dem/canopy_height.tif, kind: continuous} 

A layer can be in any projection and at any resolution: it is reprojected onto the DEM grid, by the most frequent class of the cells covered (categorical, 'mode') or their mean (continuous, 'average'), unless resampling is given. Categorical layers are stored as integers (-1 where the source has no data), continuous ones as floats (NaN). 

They are used by name in the clustering: a continuous layer in sampling.toposub.clustering_features, a categorical one as sampling.toposub.clustering_groups (clusters never mix its classes) or clustering_mask (cells at 1). Each point gets the value of each layer: for a cluster, the most frequent class and its share of the cluster area (<name>_share, %), or the mean; for a point of a csv or a DEM cell, the value of its cell. 

The layers have their own record in ds_param.nc (attribute topopyscale_layers): adding, changing or removing a layer redoes that layer only, not the slope or the sky view factor. The clustering is computed again when a layer it uses changes; the values of the other layers in the points are updated without computing the points again. 

S. Filhol, J. Fiddes and contributors 

**Global Variables**
---------------
- **ATTR**
- **KINDS**
- **RESAMPLING**
- **DEFAULT_RESAMPLING**
- **KEYS**
- **NODATA**
- **RESERVED**

---

<a href="https://github.com/ArcticSnow/TopoPyScale/TopoPyScale/dem_layers.py#L51"><img align="right" style="float:right;" src="https://img.shields.io/badge/-source-cccccc?style=flat-square"></a>

## <kbd>function</kbd> `check`

```python
check(layers, features=None, groups=None, mask=None)
```

Problems of dem.layers and of the toposub keys that name layers, as messages (config_schema). 



**Args:**
 
 - <b>`layers`</b> (dict):  dem.layers 
 - <b>`features`</b> (dict):  sampling.toposub.clustering_features 
 - <b>`groups, mask (str)`</b>:  sampling.toposub.clustering_groups and clustering_mask 


---

<a href="https://github.com/ArcticSnow/TopoPyScale/TopoPyScale/dem_layers.py#L101"><img align="right" style="float:right;" src="https://img.shields.io/badge/-source-cccccc?style=flat-square"></a>

## <kbd>function</kbd> `specs`

```python
specs(config)
```

The layers of a configuration: {name: dict(file (Path), kind, resampling, band, nodata, classes)}. 


---

<a href="https://github.com/ArcticSnow/TopoPyScale/TopoPyScale/dem_layers.py#L119"><img align="right" style="float:right;" src="https://img.shields.io/badge/-source-cccccc?style=flat-square"></a>

## <kbd>function</kbd> `settings`

```python
settings(spec)
```

What a layer is made with, but its file. 


---

<a href="https://github.com/ArcticSnow/TopoPyScale/TopoPyScale/dem_layers.py#L124"><img align="right" style="float:right;" src="https://img.shields.io/badge/-source-cccccc?style=flat-square"></a>

## <kbd>function</kbd> `record`

```python
record(spec)
```

Provenance of a layer: its settings and the content of its file. 


---

<a href="https://github.com/ArcticSnow/TopoPyScale/TopoPyScale/dem_layers.py#L131"><img align="right" style="float:right;" src="https://img.shields.io/badge/-source-cccccc?style=flat-square"></a>

## <kbd>function</kbd> `used_in_clustering`

```python
used_in_clustering(config)
```

Names of the layers the clustering uses (features, groups, mask). 


---

<a href="https://github.com/ArcticSnow/TopoPyScale/TopoPyScale/dem_layers.py#L140"><img align="right" style="float:right;" src="https://img.shields.io/badge/-source-cccccc?style=flat-square"></a>

## <kbd>function</kbd> `on_grid`

```python
on_grid(spec, like, epsg)
```

A layer reprojected onto the grid of like (a DataArray (y, x) of ds_param), as a DataArray (y, x). 


---

<a href="https://github.com/ArcticSnow/TopoPyScale/TopoPyScale/dem_layers.py#L179"><img align="right" style="float:right;" src="https://img.shields.io/badge/-source-cccccc?style=flat-square"></a>

## <kbd>function</kbd> `update`

```python
update(ds_param, layers, epsg)
```

Add, redo or remove the layers of ds_param so that they are those of layers (specs()): only the layers whose settings or file changed are redone. 



**Returns:**
 
 - <b>`(dataset, list of messages)`</b>:  ds_param, and what changed (empty: nothing) 


---

<a href="https://github.com/ArcticSnow/TopoPyScale/TopoPyScale/dem_layers.py#L213"><img align="right" style="float:right;" src="https://img.shields.io/badge/-source-cccccc?style=flat-square"></a>

## <kbd>function</kbd> `classes`

```python
classes(ds_param, name)
```

Labels of the classes of a categorical layer, {code: label} ({} if none). 


---

<a href="https://github.com/ArcticSnow/TopoPyScale/TopoPyScale/dem_layers.py#L219"><img align="right" style="float:right;" src="https://img.shields.io/badge/-source-cccccc?style=flat-square"></a>

## <kbd>function</kbd> `point_values`

```python
point_values(ds_param, points, names, by_cluster)
```

Values of layers for the points: categorical, the most frequent class of the cells of a cluster and its share of the cluster area (<name>_share, %, NaN for a point of a csv or a DEM cell); continuous, the mean of the cells. Points of a csv or DEM cells take the value of their cell (by_cluster False). 



**Args:**
 
 - <b>`ds_param`</b> (dataset):  DEM parameters with the layers (and point_ind, the cluster of each cell, if by_cluster) 
 - <b>`points`</b> (dataframe):  the points (point_ind; x, y) 
 - <b>`names`</b> (list):  layers 
 - <b>`by_cluster`</b> (bool):  the points are clusters of the cells (toposub) 



**Returns:**
 
 - <b>`dataframe`</b>:  one column per layer (and <name>_share per categorical layer), index of points 


