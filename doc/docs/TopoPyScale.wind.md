<!-- markdownlint-disable -->

<a href="https://github.com/ArcticSnow/TopoPyScale/TopoPyScale/wind.py#L0"><img align="right" style="float:right;" src="https://img.shields.io/badge/-source-cccccc?style=flat-square"></a>

# <kbd>module</kbd> `TopoPyScale.wind`
Wind downscaling options: blending with the ERA5 10 m wind, and the terrain modification of MicroMet or of Helbig et al. (2017). 

TopoSCALE takes the wind of the pressure levels at the elevation of the point: free-atmosphere wind, without the drag of the surface. Two options change it, alone or together (config toposcale.wind_downscaling): 


- surface_blend: u = u_pl + w (u10 - u_pl), and the same for v, with u10, v10 the ERA5 10 m wind interpolated to  the point. w is a constant in [0, 1], or 'surface_effect': the terrain weight of the surface-effect correction of  temperature (toposcale.surface_effect, REDCAPP or DReaMIT), clipped to [0, 1]: points coupled to the ERA5 surface  (valleys) get its wind, exposed points (ridges) keep the free-atmosphere wind. This reuse of the temperature  weight is a TopoPyScale assumption, not a published method. 
- terrain: liston_elder, the wind weighting and diverting factors of MicroMet (Liston and Elder, 2006, J.  Hydrometeorol. 7, 217-234), applied after the blending: 

 Ws = W (1 + gs Os + gc Oc),       direction + Od,     Od = -0.5 Os sin(2 (xi - theta)) 

 with theta the direction the wind blows from, xi the azimuth the slope faces (both clockwise from north),  Os = beta cos(theta - xi) the slope in the direction of the wind (beta: slope), and Oc the curvature of the terrain  over the length scale eta, both scaled to [-0.5, 0.5] over the DEM: Os by twice the steepest slope of the DEM, Oc  by twice its largest absolute curvature. gs = 0.58, gc = 0.42 and eta = 500 m are the values of MicroMet and  SnowModel. 
- terrain: helbig, the downscaling of Helbig et al. (2017, J. Geophys. Res. Atmos. 122, 651-667,  doi:10.1002/2016JD025593, eqs. 5-6), fitted on ARPS wind fields over 7232 Gaussian random topographies (neutral  stratification). It scales the speed of the ERA5 10 m wind in the blend, not its direction: 

 u = u_pl + w (X u10 - u_pl), and the same for v 

 X redistributes a near-surface wind of the coarse grid over the resolved terrain, from the Laplacian of the  elevations lap = (sum of the 4 neighbours - 4 z) / (4 h) and the mean square slope mu = sqrt((dz/dx^2 + dz/dy^2)  / 2) of the cell, both over h = 30 m, the cell size of the fit (the nearest multiple of the DEM cell): ridges  (lap < 0) faster, hollows slower, steep slopes slower. A cluster takes the mean of X over its cells. The  pressure-level wind is left as it is: taken at the elevation of the point, it is already the wind of exposed  terrain, and X would count the exposure twice (at Weissfluhjoch, January 2020, X = 1.5 brings its mean of 5.6 m s-1  to 8.5, against 5.2 measured). The subgrid factor of the paper (eqs. 3-4, the drag of the terrain unresolved by  the coarse model) is not applied: the ERA5 10 m wind already has the drag of the unresolved orography of the IFS  (turbulent orographic form drag, since cycle 31r1). helbig needs the blend: surface_blend 1 is the method of the  paper; surface_effect keeps the free-atmosphere wind on exposed points. 

Config:  toposcale:  wind_downscaling:  surface_blend: 0            # weight of the ERA5 10 m wind: 0 (off), a value in [0, 1], or surface_effect  terrain: none               # none, liston_elder or helbig  slope_weight: 0.58          # gs  curvature_weight: 0.42      # gc  curvature_length: 500       # eta [m] 

**Global Variables**
---------------
- **TERRAIN_METHODS**
- **POINT_KEYS**
- **HELBIG_DX**
- **HELBIG_FINE**
- **BLOCK_CELLS**
- **DEFAULTS**
- **U10**
- **V10**

---

<a href="https://github.com/ArcticSnow/TopoPyScale/TopoPyScale/wind.py#L69"><img align="right" style="float:right;" src="https://img.shields.io/badge/-source-cccccc?style=flat-square"></a>

## <kbd>function</kbd> `config`

```python
config(cfg)
```

Options of toposcale.wind_downscaling with their defaults; checks the values. 


---

<a href="https://github.com/ArcticSnow/TopoPyScale/TopoPyScale/wind.py#L95"><img align="right" style="float:right;" src="https://img.shields.io/badge/-source-cccccc?style=flat-square"></a>

## <kbd>function</kbd> `needs_surface_wind`

```python
needs_surface_wind(cfg)
```






---

<a href="https://github.com/ArcticSnow/TopoPyScale/TopoPyScale/wind.py#L100"><img align="right" style="float:right;" src="https://img.shields.io/badge/-source-cccccc?style=flat-square"></a>

## <kbd>function</kbd> `curvature`

```python
curvature(z, dx, eta)
```

Terrain curvature of MicroMet on a grid: the mean over the four directions (S-N, W-E, SW-NE, NW-SE) of the elevation of the cell minus the mean of its two neighbours at distance eta, divided by 2 eta (2 sqrt(2) eta on the diagonals). Neighbours beyond the edge take the value of the edge. For a whole grid in memory; setup() reads the DEM by blocks (same values). 



**Args:**
 
 - <b>`z`</b> (array):  elevation [m], (y, x), NaN for no data 
 - <b>`dx`</b> (float):  cell size [m] 
 - <b>`eta`</b> (float):  length scale [m], about half the wavelength of the topographic features 



**Returns:**
 
 - <b>`array`</b>:  curvature [m-1 times m / m], (y, x) 


---

<a href="https://github.com/ArcticSnow/TopoPyScale/TopoPyScale/wind.py#L135"><img align="right" style="float:right;" src="https://img.shields.io/badge/-source-cccccc?style=flat-square"></a>

## <kbd>function</kbd> `helbig_terrain`

```python
helbig_terrain(z, dx, spacing=30.0)
```

Terrain parameters of Helbig et al. (2017, eqs. 2 and 5) on a grid, over the cell size of the fit: the dimensionless Laplacian lap = (z(x-h) + z(x+h) + z(y-h) + z(y+h) - 4 z) / (4 h) and the squared gradient g2 = dz/dx^2 + dz/dy^2 (centred differences), with h the multiple of the DEM cell nearest to spacing. Neighbours beyond the edge take the value of the edge. 



**Args:**
 
 - <b>`z`</b> (array):  elevation [m], (y, x), NaN for no data 
 - <b>`dx`</b> (float):  cell size [m] 
 - <b>`spacing`</b> (float):  cell size of the fit [m] (30 m) 



**Returns:**
 lap, g2 (arrays (y, x), NaN where z is), h [m] 


---

<a href="https://github.com/ArcticSnow/TopoPyScale/TopoPyScale/wind.py#L157"><img align="right" style="float:right;" src="https://img.shields.io/badge/-source-cccccc?style=flat-square"></a>

## <kbd>function</kbd> `helbig_step`

```python
helbig_step(dx, spacing=30.0)
```

Number of DEM cells nearest to the cell size of the fit. 


---

<a href="https://github.com/ArcticSnow/TopoPyScale/TopoPyScale/wind.py#L173"><img align="right" style="float:right;" src="https://img.shields.io/badge/-source-cccccc?style=flat-square"></a>

## <kbd>function</kbd> `helbig_fine`

```python
helbig_fine(lap, mu)
```

Downscaling factor of Helbig et al. (2017, eq. 6), X = (1 - a lap / (1 + a |lap|^b)) c / (1 + d mu^e), floored at 0 (reached for lap above about 1, far beyond the fit, |lap| < 0.3). 



**Args:**
 
 - <b>`lap`</b>:  Laplacian of the elevations (helbig_terrain), positive in hollows 
 - <b>`mu`</b>:  mean square slope of the cell, sqrt(g2 / 2) 


---

<a href="https://github.com/ArcticSnow/TopoPyScale/TopoPyScale/wind.py#L208"><img align="right" style="float:right;" src="https://img.shields.io/badge/-source-cccccc?style=flat-square"></a>

## <kbd>function</kbd> `nearest_index`

```python
nearest_index(coords, values)
```

Index of the coordinate nearest to each value (coords sorted, ascending or descending). 


---

<a href="https://github.com/ArcticSnow/TopoPyScale/TopoPyScale/wind.py#L222"><img align="right" style="float:right;" src="https://img.shields.io/badge/-source-cccccc?style=flat-square"></a>

## <kbd>function</kbd> `terrain_at_points`

```python
terrain_at_points(ds_param, df, per_cluster, halo, kernel, block_cells=None)
```

Terrain parameters of the DEM at the points, reading the DEM by blocks of rows: the mean over the cells of each cluster (per_cluster, labels ds_param.point_name), or the value of the cell nearest to each point. 



**Args:**
 
 - <b>`ds_param`</b> (dataset):  DEM parameters (elevation (y, x), point_name for clusters) 
 - <b>`df`</b> (dataframe):  points (point_name, x, y) 
 - <b>`halo`</b> (int):  cells around each cell that the kernel reads 
 - <b>`kernel`</b> (callable):  kernel(p) -> dict of arrays (rows, nx), p the elevation of the rows of a block padded by  halo cells (no-data cells filled with the mean elevation, the edges of the DEM repeated) 
 - <b>`block_cells`</b> (int):  cells of a block (default BLOCK_CELLS) 



**Returns:**
 dict of arrays (point,), and dict of the largest absolute value of each parameter over the DEM 


---

<a href="https://github.com/ArcticSnow/TopoPyScale/TopoPyScale/wind.py#L283"><img align="right" style="float:right;" src="https://img.shields.io/badge/-source-cccccc?style=flat-square"></a>

## <kbd>function</kbd> `setup`

```python
setup(df, cfg, ds_param, per_cluster, surface=None)
```

Terrain parameters of the points for the wind options, and the argument wind of toposcale_core.downscale_block. 



**Args:**
 
 - <b>`df`</b> (dataframe):  df_centroids (point_name, x, y, slope, aspect); columns added in place: wind_curvature for  liston_elder, wind_fine (X), wind_laplacian and wind_mu for helbig 
 - <b>`cfg`</b> (dict):  config toposcale.wind_downscaling 
 - <b>`ds_param`</b> (dataset):  DEM parameters (elevation, slope on the DEM grid, and point_name for clusters) 
 - <b>`per_cluster`</b> (bool):  terrain factor of a point = mean over the cells of its cluster (toposub), else the cell  of the point 
 - <b>`surface`</b> (dict):  the surface-effect setup (surface_effect.setup), for surface_blend: surface_effect 



**Returns:**
 dict for downscale_block(wind=...), or None when both options are off 


