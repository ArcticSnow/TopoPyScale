<!-- markdownlint-disable -->

<a href="https://github.com/ArcticSnow/TopoPyScale/TopoPyScale/reproduce.py#L0"><img align="right" style="float:right;" src="https://img.shields.io/badge/-source-cccccc?style=flat-square"></a>

# <kbd>module</kbd> `TopoPyScale.reproduce`
outputs/reproduce.yml: what made the outputs of a project, to make them again. 

The file is a config.yml holding the complete configuration of the project (every key with the value used, the defaults and the values TopoPyScale works out, such as the pressure levels, included), and under the key topopyscale_environment the software that made the outputs: TopoPyScale version and git commit (with its local changes, if any), Python, the versions of the main packages, the command installing that TopoPyScale, and when each step last wrote its output. It is updated each time a step writes an output. 

To make the outputs again, install the TopoPyScale it gives, then run it as a config: 

 topopyscale run outputs/reproduce.yml 

Topoclass (and topopyscale check) say when the TopoPyScale running differs from the one recorded. Each output also holds its own software record (provenance.software()), so it can be traced when copied without the file. 

S. Filhol, J. Fiddes and contributors 

**Global Variables**
---------------
- **ENV_KEY**
- **FILE**
- **HEADER**

---

<a href="https://github.com/ArcticSnow/TopoPyScale/TopoPyScale/reproduce.py#L39"><img align="right" style="float:right;" src="https://img.shields.io/badge/-source-cccccc?style=flat-square"></a>

## <kbd>function</kbd> `complete_config`

```python
complete_config(config)
```

The configuration of a project as plain data: every key of the schema with the value used (defaults included). 



**Args:**
 
 - <b>`config`</b>:  configuration of Topoclass (config_schema.load_config, completed by Topoclass) 



**Returns:**
 
 - <b>`dict`</b>:  nested sections; values given in Python that YAML cannot hold (an xarray hook) are listed in hooks 
 - <b>`list`</b>:  keys of these values 


---

<a href="https://github.com/ArcticSnow/TopoPyScale/TopoPyScale/reproduce.py#L60"><img align="right" style="float:right;" src="https://img.shields.io/badge/-source-cccccc?style=flat-square"></a>

## <kbd>function</kbd> `read`

```python
read(path)
```

The topopyscale_environment of a reproduce.yml (or of a config holding one), {} if none. 


---

<a href="https://github.com/ArcticSnow/TopoPyScale/TopoPyScale/reproduce.py#L69"><img align="right" style="float:right;" src="https://img.shields.io/badge/-source-cccccc?style=flat-square"></a>

## <kbd>function</kbd> `write`

```python
write(config, step, path=None)
```

Update outputs/reproduce.yml after a step wrote its output: the complete configuration, the software running and the time and software of each step. 



**Args:**
 
 - <b>`config`</b>:  configuration of the project (Topoclass.config) 
 - <b>`step`</b> (str):  step that wrote its output (dem_param, sampling, horizons, downscaling, export:<name>) 
 - <b>`path`</b> (Path):  file. Default outputs/reproduce.yml 



**Returns:**
 Path of the file 


---

<a href="https://github.com/ArcticSnow/TopoPyScale/TopoPyScale/reproduce.py#L112"><img align="right" style="float:right;" src="https://img.shields.io/badge/-source-cccccc?style=flat-square"></a>

## <kbd>function</kbd> `check`

```python
check(env)
```

Messages when the software recorded in a reproduce.yml differs from the one running: [] if the same. 



**Args:**
 
 - <b>`env`</b> (dict):  topopyscale_environment of the config 


