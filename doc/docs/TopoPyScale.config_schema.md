<!-- markdownlint-disable -->

<a href="https://github.com/ArcticSnow/TopoPyScale/TopoPyScale/config_schema.py#L0"><img align="right" style="float:right;" src="https://img.shields.io/badge/-source-cccccc?style=flat-square"></a>

# <kbd>module</kbd> `TopoPyScale.config_schema`
The keys of config.yml that TopoPyScale reads, with their default value, type and allowed values, in one table. load_config() reads a config.yml (or a dictionary), applies overrides, fills the defaults and checks the values, so that the code reads every key without a default of its own. 

 from TopoPyScale.config_schema import load_config  config, messages = load_config('config.yml', overrides={'sampling.toposub.n_clusters': 30}) 

S. Filhol, J. Fiddes and contributors 

**Global Variables**
---------------
- **NUMBER**
- **DATE**
- **PATH**
- **CLIMATE**
- **WIND**
- **FEATURES**
- **SCHEMA**
- **ALIASES**
- **YAML_TYPES**
- **ERA5_LEVELS**

---

<a href="https://github.com/ArcticSnow/TopoPyScale/TopoPyScale/config_schema.py#L153"><img align="right" style="float:right;" src="https://img.shields.io/badge/-source-cccccc?style=flat-square"></a>

## <kbd>function</kbd> `plevels_for_dem`

```python
plevels_for_dem(dem_file, margin_m=500.0)
```

Default climate.<source>.plevels: the ERA5 levels from 1000 hPa up to the first one above the highest cell of the DEM plus a margin, by the standard atmosphere. 



**Args:**
 
 - <b>`dem_file`</b> (str):  DEM 
 - <b>`margin_m`</b> (float):  height above the highest cell [m] 



**Returns:**
 
 - <b>`list`</b>:  levels [hPa], ascending 
 - <b>`float`</b>:  highest elevation of the DEM [m] 


---

<a href="https://github.com/ArcticSnow/TopoPyScale/TopoPyScale/config_schema.py#L218"><img align="right" style="float:right;" src="https://img.shields.io/badge/-source-cccccc?style=flat-square"></a>

## <kbd>function</kbd> `apply_overrides`

```python
apply_overrides(cfg, overrides)
```

Set values of a configuration in place. 



**Args:**
 
 - <b>`cfg`</b> (dict):  configuration 
 - <b>`overrides`</b> (dict):  dotted keys ({'sampling.toposub.n_clusters': 30}) or nested sections 
 - <b>`({'sampling'`</b>:  {'toposub': {'n_clusters': 30}}}), or both 


---

<a href="https://github.com/ArcticSnow/TopoPyScale/TopoPyScale/config_schema.py#L235"><img align="right" style="float:right;" src="https://img.shields.io/badge/-source-cccccc?style=flat-square"></a>

## <kbd>function</kbd> `flat_overrides`

```python
flat_overrides(overrides)
```

Overrides as dotted keys: {'sampling': {'toposub': {'n_clusters': 30}}} -> {'sampling.toposub.n_clusters': 30}. The values of data keys (config_check.DATA_KEYS) are kept whole. 


---

<a href="https://github.com/ArcticSnow/TopoPyScale/TopoPyScale/config_schema.py#L326"><img align="right" style="float:right;" src="https://img.shields.io/badge/-source-cccccc?style=flat-square"></a>

## <kbd>function</kbd> `defaults`

```python
defaults(source='era5')
```

Default configuration, as a nested dictionary (keys without a default are left out). 


---

<a href="https://github.com/ArcticSnow/TopoPyScale/TopoPyScale/config_schema.py#L339"><img align="right" style="float:right;" src="https://img.shields.io/badge/-source-cccccc?style=flat-square"></a>

## <kbd>function</kbd> `load_config`

```python
load_config(source, overrides=None)
```

Read, complete and check a configuration. 



**Args:**
 
 - <b>`source`</b> (str, Path or dict):  config.yml, or the configuration as a dictionary 
 - <b>`overrides`</b> (dict):  values replacing those of the source, as dotted keys or nested sections (see  apply_overrides) 



**Returns:**
 
 - <b>`Munch`</b>:  the configuration with the defaults of SCHEMA filled in; keys without a default, and any other  missing key, read as None 
 - <b>`list`</b>:  messages about keys TopoPyScale does not read (config_check) 



**Raises:**
 
 - <b>`FileNotFoundError`</b>:  no such config file 
 - <b>`ConfigError`</b>:  values TopoPyScale cannot use, all listed 


---

<a href="https://github.com/ArcticSnow/TopoPyScale/TopoPyScale/config_schema.py#L394"><img align="right" style="float:right;" src="https://img.shields.io/badge/-source-cccccc?style=flat-square"></a>

## <kbd>function</kbd> `complete`

```python
complete(cfg)
```

A configuration with the defaults filled in, without checks: for code and tests building a partial configuration by hand. 



**Args:**
 
 - <b>`cfg`</b> (dict):  configuration, possibly partial 



**Returns:**
 
 - <b>`Munch`</b>:  the configuration, missing keys read as None 


---

<a href="https://github.com/ArcticSnow/TopoPyScale/TopoPyScale/config_schema.py#L24"><img align="right" style="float:right;" src="https://img.shields.io/badge/-source-cccccc?style=flat-square"></a>

## <kbd>class</kbd> `ConfigError`
Values of config.yml that TopoPyScale cannot use, all listed in the message. 





---

<a href="https://github.com/ArcticSnow/TopoPyScale/TopoPyScale/config_schema.py#L28"><img align="right" style="float:right;" src="https://img.shields.io/badge/-source-cccccc?style=flat-square"></a>

## <kbd>class</kbd> `Key`
One key: default value, accepted types, allowed values, bounds, and whether it must be given. 

<a href="https://github.com/ArcticSnow/TopoPyScale/<string>"><img align="right" style="float:right;" src="https://img.shields.io/badge/-source-cccccc?style=flat-square"></a>

### <kbd>method</kbd> `Key.__init__`

```python
__init__(
    default: object = None,
    types: tuple = (),
    choices: tuple = (),
    minimum: float = None,
    maximum: float = None,
    required: object = False
) → None
```











---

_This file was automatically generated via [lazydocs](https://github.com/ml-tooling/lazydocs)._
