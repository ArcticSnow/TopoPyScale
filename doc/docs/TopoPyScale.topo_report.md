<!-- markdownlint-disable -->

<a href="https://github.com/ArcticSnow/TopoPyScale/TopoPyScale/topo_report.py#L0"><img align="right" style="float:right;" src="https://img.shields.io/badge/-source-cccccc?style=flat-square"></a>

# <kbd>module</kbd> `TopoPyScale.topo_report`
Report of a project in one HTML file (mp.report(), topopyscale report): outputs/report.html. 

The file holds its data and code: it opens in a browser without a server or a network, so it can be copied from a cluster to a laptop. It shows what exists when it is written, from any step on: 


- the project: period, sampling, points, ERA5 store, the TopoPyScale that made the outputs; 
- a map of the DEM (hillshade), coloured by a terrain parameter, an extra layer, or a downscaled variable: its mean  (total for precipitation) over the period, its value on a date (a slider over the days, weeks or months), or its  mean at an hour of the day, by month (the diurnal cycle). Clusters colour their cells; the ERA5 grid nodes; 
- for the point clicked: its terrain and its series, or its diurnal cycle, against the domain mean (clusters  weighted by their area); clicking a chart moves the map to that date or hour; 
- a table of the points, the state of the outputs (mp.status()), the physics checks, the exports and the  configuration (outputs/reproduce.yml). 

Its size is bounded: the map is reduced to MAP_PIXELS on its longest side; the series of every point are embedded at the finest step (day, week, month, year) that fits in max_values values (3 million, quantized on 16 bits, about 8 MB), with daily series of a subset of the points when that step is coarser (those asked for, and others spread over the elevations); the diurnal cycle takes at most a third of max_values. 

S. Filhol, J. Fiddes and contributors 

**Global Variables**
---------------
- **FILE**
- **MAP_PIXELS**
- **FUZZY_PIXELS**
- **FUZZY_NEIGHBOURS**
- **MAX_VALUES**
- **EXPORT_RECORDS**
- **VARIABLES**
- **AGG_STEPS**

---

<a href="https://github.com/ArcticSnow/TopoPyScale/TopoPyScale/topo_report.py#L79"><img align="right" style="float:right;" src="https://img.shields.io/badge/-source-cccccc?style=flat-square"></a>

## <kbd>function</kbd> `aggregation`

```python
aggregation(start, end)
```

Time step of the series: daily up to 3 years, weekly up to 20, monthly beyond. 


---

<a href="https://github.com/ArcticSnow/TopoPyScale/TopoPyScale/topo_report.py#L89"><img align="right" style="float:right;" src="https://img.shields.io/badge/-source-cccccc?style=flat-square"></a>

## <kbd>function</kbd> `hillshade`

```python
hillshade(z, dx, dy, azimuth=315.0, altitude=45.0)
```

Hillshade (0..255) of a north-up grid of elevations with cells dx by dy metres. 


---

<a href="https://github.com/ArcticSnow/TopoPyScale/TopoPyScale/topo_report.py#L450"><img align="right" style="float:right;" src="https://img.shields.io/badge/-source-cccccc?style=flat-square"></a>

## <kbd>function</kbd> `build`

```python
build(mp, points=None, max_values=3000000, max_pixels=700)
```

The data of the report of a project (Topoclass), as a dictionary for the template. 


---

<a href="https://github.com/ArcticSnow/TopoPyScale/TopoPyScale/topo_report.py#L518"><img align="right" style="float:right;" src="https://img.shields.io/badge/-source-cccccc?style=flat-square"></a>

## <kbd>function</kbd> `render`

```python
render(data)
```

The HTML of the report: the template with the data. 


---

<a href="https://github.com/ArcticSnow/TopoPyScale/TopoPyScale/topo_report.py#L529"><img align="right" style="float:right;" src="https://img.shields.io/badge/-source-cccccc?style=flat-square"></a>

## <kbd>function</kbd> `write`

```python
write(mp, path=None, points=None, max_values=3000000, max_pixels=700)
```

Write the report of a project. 



**Args:**
 
 - <b>`mp`</b> (Topoclass):  the project 
 - <b>`path`</b> (str):  file. Default outputs/report.html 
 - <b>`points`</b> (list):  names of points whose finer series are embedded when the maps over time are coarser 
 - <b>`max_values`</b> (int):  values of the maps over time (points x steps x variables), the size of the file 
 - <b>`max_pixels`</b> (int):  longest side of the map 



**Returns:**
 
 - <b>`Path`</b>:  the report 


