<!-- markdownlint-disable -->

<a href="https://github.com/ArcticSnow/TopoPyScale/TopoPyScale/topo_report.py#L0"><img align="right" style="float:right;" src="https://img.shields.io/badge/-source-cccccc?style=flat-square"></a>

# <kbd>module</kbd> `TopoPyScale.topo_report`
Report of a project in one HTML file (mp.report(), topopyscale report): outputs/report.html. 

The file holds its data and code: it opens in a browser without a server or a network, so it can be copied from a cluster to a laptop. It shows what exists when it is written, from any step on: 


- the project: period, sampling, points, ERA5 store, the TopoPyScale that made the outputs; 
- a map of the DEM (hillshade) with the clusters or points, coloured by a terrain parameter or the period mean (sum  for precipitation) of a downscaled variable, and the ERA5 grid nodes; 
- for the point clicked: its terrain and its series (daily, weekly or monthly means), against the domain mean  (clusters weighted by their area); 
- a table of the points, the state of the outputs (mp.status()), the physics checks, the exports and the  configuration (outputs/reproduce.yml). 

Its size is bounded: the map is reduced to MAP_PIXELS on its longest side, and the series of at most max_values values (2.5 million, about 7 MB) are embedded, quantized on 16 bits. With more points than fit, a subset spread over the elevations is embedded (and the points asked for); the others are on the map and in the table. 

S. Filhol, J. Fiddes and contributors 

**Global Variables**
---------------
- **FILE**
- **MAP_PIXELS**
- **MAX_VALUES**
- **EXPORT_RECORDS**
- **VARIABLES**

---

<a href="https://github.com/ArcticSnow/TopoPyScale/TopoPyScale/topo_report.py#L73"><img align="right" style="float:right;" src="https://img.shields.io/badge/-source-cccccc?style=flat-square"></a>

## <kbd>function</kbd> `aggregation`

```python
aggregation(start, end)
```

Time step of the series: daily up to 3 years, weekly up to 20, monthly beyond. 


---

<a href="https://github.com/ArcticSnow/TopoPyScale/TopoPyScale/topo_report.py#L83"><img align="right" style="float:right;" src="https://img.shields.io/badge/-source-cccccc?style=flat-square"></a>

## <kbd>function</kbd> `hillshade`

```python
hillshade(z, dx, dy, azimuth=315.0, altitude=45.0)
```

Hillshade (0..255) of a north-up grid of elevations with cells dx by dy metres. 


---

<a href="https://github.com/ArcticSnow/TopoPyScale/TopoPyScale/topo_report.py#L333"><img align="right" style="float:right;" src="https://img.shields.io/badge/-source-cccccc?style=flat-square"></a>

## <kbd>function</kbd> `build`

```python
build(mp, points=None, max_values=2500000, max_pixels=700)
```

The data of the report of a project (Topoclass), as a dictionary for the template. 


---

<a href="https://github.com/ArcticSnow/TopoPyScale/TopoPyScale/topo_report.py#L390"><img align="right" style="float:right;" src="https://img.shields.io/badge/-source-cccccc?style=flat-square"></a>

## <kbd>function</kbd> `render`

```python
render(data)
```

The HTML of the report: the template with the data. 


---

<a href="https://github.com/ArcticSnow/TopoPyScale/TopoPyScale/topo_report.py#L401"><img align="right" style="float:right;" src="https://img.shields.io/badge/-source-cccccc?style=flat-square"></a>

## <kbd>function</kbd> `write`

```python
write(mp, path=None, points=None, max_values=2500000, max_pixels=700)
```

Write the report of a project. 



**Args:**
 
 - <b>`mp`</b> (Topoclass):  the project 
 - <b>`path`</b> (str):  file. Default outputs/report.html 
 - <b>`points`</b> (list):  names of points whose series are embedded whatever their number 
 - <b>`max_values`</b> (int):  values of series embedded (points x time steps x variables) 
 - <b>`max_pixels`</b> (int):  longest side of the map 



**Returns:**
 
 - <b>`Path`</b>:  the report 


