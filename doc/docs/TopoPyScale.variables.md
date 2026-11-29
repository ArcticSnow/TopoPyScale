<!-- markdownlint-disable -->

<a href="https://github.com/ArcticSnow/TopoPyScale/TopoPyScale/variables.py#L0"><img align="right" style="float:right;" src="https://img.shields.io/badge/-source-cccccc?style=flat-square"></a>

# <kbd>module</kbd> `TopoPyScale.variables`
What it takes to downscale each variable. 

The TopoSCALE equations (toposcale_core.downscale_block) compute each downscaled variable from ERA5 fields, from parameters of the DEM at the points, from the solar geometry and horizons, and from other downscaled variables. The table RULES gives these dependencies; resolve() follows them from the target variables of a project (outputs.variables in config.yml) and its options, and returns what the workflow needs: 


- the variables to downscale and store (targets), and those to compute on the way (compute), 
- the ERA5 fields to fetch and read (pressure levels and surface), 
- the DEM parameters to compute (the sky view factor is the slow one), whether horizons and the solar geometry are  needed. 

A target variable that needs no shortwave skips the horizons and the solar geometry; one that needs no surface field skips the hourly surface requests of ERA5. Each variable is computed by the same equations whatever the targets: downscaled alone, it is the same, value for value, as downscaled with all the others. 

S. Filhol, J. Fiddes and contributors 

**Global Variables**
---------------
- **OUTPUTS**
- **SHORTWAVE**
- **LONGWAVE**
- **SURFACE_DIAGNOSTICS**
- **KNOWN**
- **PLEV**
- **SURF**
- **RULES**

---

<a href="https://github.com/ArcticSnow/TopoPyScale/TopoPyScale/variables.py#L100"><img align="right" style="float:right;" src="https://img.shields.io/badge/-source-cccccc?style=flat-square"></a>

## <kbd>function</kbd> `targets_of`

```python
targets_of(variables)
```

The target variables of outputs.variables: 'all' (or None) is every variable of OUTPUTS. 


---

<a href="https://github.com/ArcticSnow/TopoPyScale/TopoPyScale/variables.py#L109"><img align="right" style="float:right;" src="https://img.shields.io/badge/-source-cccccc?style=flat-square"></a>

## <kbd>function</kbd> `unknown`

```python
unknown(variables)
```

Names of outputs.variables that are not downscaled variables. 


---

<a href="https://github.com/ArcticSnow/TopoPyScale/TopoPyScale/variables.py#L114"><img align="right" style="float:right;" src="https://img.shields.io/badge/-source-cccccc?style=flat-square"></a>

## <kbd>function</kbd> `resolve`

```python
resolve(
    variables='all',
    surface_effect=False,
    diagnostics=False,
    wind_blend=False,
    wind_terrain=False,
    direct_diffuse='empirical',
    terrain_albedo=False,
    exports=(),
    features=()
)
```

What it takes to downscale the target variables. 



**Args:**
 
 - <b>`variables`</b>:  outputs.variables: 'all', or a list of downscaled variables (KNOWN) 
 - <b>`surface_effect`</b> (bool):  toposcale.surface_effect corrects t and q (method redcapp or dreamit) 
 - <b>`diagnostics`</b> (bool):  the surface-effect diagnostics (t_pl, dT_surf, dTd_surf) are stored with t, q or LW,  with or without the correction 
 - <b>`wind_blend`</b> (bool):  wind blended with the ERA5 10 m wind 
 - <b>`wind_terrain`</b> (bool):  wind corrected by the slope and curvature (liston_elder) 
 - <b>`direct_diffuse`</b> (str):  'era5': the direct/diffuse split of the shortwave from the ERA5 direct radiation 
 - <b>`terrain_albedo`</b> (bool):  the terrain reflects shortwave (SW_terrain stored with the shortwave) 
 - <b>`exports`</b> (iterable):  (name, variables it needs) of the exports of the project 
 - <b>`features`</b> (iterable):  clustering features (their DEM parameters are needed) 



**Returns:**
 Needs 


---

<a href="https://github.com/ArcticSnow/TopoPyScale/TopoPyScale/variables.py#L200"><img align="right" style="float:right;" src="https://img.shields.io/badge/-source-cccccc?style=flat-square"></a>

## <kbd>function</kbd> `from_config`

```python
from_config(config, exports=None)
```

What the project of a configuration takes: resolve() with its outputs.variables, options, exports and clustering features. 



**Args:**
 
 - <b>`config`</b>:  configuration of Topoclass (config_schema.load_config) 
 - <b>`exports`</b> (list):  (name, variables) of the exports. Default: those of outputs.exports (topo_export.EXPORTS) 


---

<a href="https://github.com/ArcticSnow/TopoPyScale/TopoPyScale/variables.py#L35"><img align="right" style="float:right;" src="https://img.shields.io/badge/-source-cccccc?style=flat-square"></a>

## <kbd>class</kbd> `Rule`
What a downscaled variable is computed from. 

<a href="https://github.com/ArcticSnow/TopoPyScale/<string>"><img align="right" style="float:right;" src="https://img.shields.io/badge/-source-cccccc?style=flat-square"></a>

### <kbd>method</kbd> `Rule.__init__`

```python
__init__(
    uses: tuple = (),
    plev: tuple = (),
    surf: tuple = (),
    dem: tuple = (),
    solar: bool = False
) → None
```









---

<a href="https://github.com/ArcticSnow/TopoPyScale/TopoPyScale/variables.py#L69"><img align="right" style="float:right;" src="https://img.shields.io/badge/-source-cccccc?style=flat-square"></a>

## <kbd>class</kbd> `Needs`
What a set of target variables takes, from resolve(). 

<a href="https://github.com/ArcticSnow/TopoPyScale/<string>"><img align="right" style="float:right;" src="https://img.shields.io/badge/-source-cccccc?style=flat-square"></a>

### <kbd>method</kbd> `Needs.__init__`

```python
__init__(
    targets: list = <factory>,
    compute: set = <factory>,
    plev: list = <factory>,
    surf: list = <factory>,
    dem: set = <factory>,
    solar: bool = False,
    added: dict = <factory>
) → None
```






---

#### <kbd>property</kbd> Needs.horizons





---

#### <kbd>property</kbd> Needs.svf







---

<a href="https://github.com/ArcticSnow/TopoPyScale/TopoPyScale/variables.py#L88"><img align="right" style="float:right;" src="https://img.shields.io/badge/-source-cccccc?style=flat-square"></a>

### <kbd>method</kbd> `Needs.describe`

```python
describe()
```

Lines saying what the targets take. 




---

_This file was automatically generated via [lazydocs](https://github.com/ml-tooling/lazydocs)._
