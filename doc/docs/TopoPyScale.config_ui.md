<!-- markdownlint-disable -->

<a href="https://github.com/ArcticSnow/TopoPyScale/TopoPyScale/config_ui.py#L0"><img align="right" style="float:right;" src="https://img.shields.io/badge/-source-cccccc?style=flat-square"></a>

# <kbd>module</kbd> `TopoPyScale.config_ui`
What the configuration tools show of the keys of config.yml: the interactive `topopyscale init` (config_wizard.py) and the config builder of the documentation (doc/make_config_builder.py). Everything comes from the code, so the tools cannot drift from it: 


- the default, types, allowed values and bounds of each key: config_schema.SCHEMA, 
- its help: the comment of the key in config_reference.yml (the example of the documentation), 
- its group (GROUPS), and when it applies (WHEN: n_clusters with toposub, the MicroMet weights with liston_elder...), 
- the variables, exports and dependency table: variables.py and topo_export.EXPORT_VARIABLES. 

S. Filhol, J. Fiddes and contributors 

**Global Variables**
---------------
- **CPU_CORES**
- **ESSENTIAL**
- **ADVANCED**
- **TOPOSUB**
- **WHEN**

---

<a href="https://github.com/ArcticSnow/TopoPyScale/TopoPyScale/config_ui.py#L59"><img align="right" style="float:right;" src="https://img.shields.io/badge/-source-cccccc?style=flat-square"></a>

## <kbd>function</kbd> `key_help`

```python
key_help()
```

Help of each key: its comment in config_reference.yml, else the comment lines above it (a block of comment lines applies to the keys after it, until a blank line). 


---

<a href="https://github.com/ArcticSnow/TopoPyScale/TopoPyScale/config_ui.py#L105"><img align="right" style="float:right;" src="https://img.shields.io/badge/-source-cccccc?style=flat-square"></a>

## <kbd>function</kbd> `group_of`

```python
group_of(key)
```

Title of the group of a key, whether it is one of the essential keys, and its rank in the group. 


---

<a href="https://github.com/ArcticSnow/TopoPyScale/TopoPyScale/config_ui.py#L117"><img align="right" style="float:right;" src="https://img.shields.io/badge/-source-cccccc?style=flat-square"></a>

## <kbd>function</kbd> `condition`

```python
condition(key)
```

(key, values) when a key applies only for some values of another, else None. 


---

<a href="https://github.com/ArcticSnow/TopoPyScale/TopoPyScale/config_ui.py#L127"><img align="right" style="float:right;" src="https://img.shields.io/badge/-source-cccccc?style=flat-square"></a>

## <kbd>function</kbd> `applies`

```python
applies(key, values)
```

Whether a key applies, given the values of the others (dotted keys, defaults for those not given). 


---

<a href="https://github.com/ArcticSnow/TopoPyScale/TopoPyScale/config_ui.py#L155"><img align="right" style="float:right;" src="https://img.shields.io/badge/-source-cccccc?style=flat-square"></a>

## <kbd>function</kbd> `keys`

```python
keys()
```

Every key of the schema, in the order of the tools: essential keys, then the advanced groups. 



**Returns:**
 
 - <b>`list of dict`</b>:  key, group, essential, default, types, choices, minimum, maximum, required (True, False,  'toposub' or 'points'), when ([key, [values]] or None), help 


---

<a href="https://github.com/ArcticSnow/TopoPyScale/TopoPyScale/config_ui.py#L188"><img align="right" style="float:right;" src="https://img.shields.io/badge/-source-cccccc?style=flat-square"></a>

## <kbd>function</kbd> `variables_data`

```python
variables_data()
```

The dependency table of variables.py and the variables each export reads, as JSON data. 


---

<a href="https://github.com/ArcticSnow/TopoPyScale/TopoPyScale/config_ui.py#L206"><img align="right" style="float:right;" src="https://img.shields.io/badge/-source-cccccc?style=flat-square"></a>

## <kbd>function</kbd> `ui_data`

```python
ui_data()
```

The data of the config builder: keys, groups, variables, exports, source of the climate keys. 


---

<a href="https://github.com/ArcticSnow/TopoPyScale/TopoPyScale/config_ui.py#L216"><img align="right" style="float:right;" src="https://img.shields.io/badge/-source-cccccc?style=flat-square"></a>

## <kbd>function</kbd> `config_yaml`

```python
config_yaml(values, header=None, comments=True)
```

A config.yml from dotted keys and values, in the order of the schema, each key with its help as a comment. 



**Args:**
 
 - <b>`values`</b> (dict):  dotted keys (climate.<source>.* written as climate.era5.*) -> value 
 - <b>`header`</b> (str):  comment lines at the top 
 - <b>`comments`</b> (bool):  write the help of each key 



**Returns:**
 str 


