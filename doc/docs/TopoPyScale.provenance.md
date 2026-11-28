<!-- markdownlint-disable -->

<a href="https://github.com/ArcticSnow/TopoPyScale/TopoPyScale/provenance.py#L0"><img align="right" style="float:right;" src="https://img.shields.io/badge/-source-cccccc?style=flat-square"></a>

# <kbd>module</kbd> `TopoPyScale.provenance`
What each output of a project was made from: the settings and the input files of the step that wrote it. A step reuses its output only if these are unchanged, and says what changed otherwise. The record is stored in the output itself (attribute topopyscale_provenance of ds_param.nc, df_centroids.pck, da_horizon.nc and the zarr store of the downscaled points), so it follows the file when it is copied. 

Each step has a version (STEP_VERSIONS), raised when its computation changes, so that outputs of an earlier computation are recomputed. 

S. Filhol, J. Fiddes and contributors 

**Global Variables**
---------------
- **ATTR**
- **STEP_VERSIONS**

---

<a href="https://github.com/ArcticSnow/TopoPyScale/TopoPyScale/provenance.py#L25"><img align="right" style="float:right;" src="https://img.shields.io/badge/-source-cccccc?style=flat-square"></a>

## <kbd>function</kbd> `file_signature`

```python
file_signature(path, chunk=4194304)
```

sha256 of the content of a file (cached for the same size and modification time), None if no file. 


---

<a href="https://github.com/ArcticSnow/TopoPyScale/TopoPyScale/provenance.py#L48"><img align="right" style="float:right;" src="https://img.shields.io/badge/-source-cccccc?style=flat-square"></a>

## <kbd>function</kbd> `directory_signature`

```python
directory_signature(path)
```

Signature of the metadata files of a folder: the zarr.json files of a zarr store (zarr v3), or its .zarray, .zattrs, .zgroup and .zmetadata files (zarr v2). They hold the shapes, chunks and attributes of the arrays: a store extended in time or rewritten with other variables gets another signature. 


---

<a href="https://github.com/ArcticSnow/TopoPyScale/TopoPyScale/provenance.py#L62"><img align="right" style="float:right;" src="https://img.shields.io/badge/-source-cccccc?style=flat-square"></a>

## <kbd>function</kbd> `climate_signature`

```python
climate_signature(store, start, end)
```

Signature of what a zarr climate store holds for a period: its variables and their attributes, its levels and grid, and its time steps within the period. A store extended to other years keeps its signature for the period; a store with other variables, another grid, or other time steps in the period gets another one. Values replaced in place, with the same layout, are not seen: delete the downscaled store to recompute it after that. 


---

<a href="https://github.com/ArcticSnow/TopoPyScale/TopoPyScale/provenance.py#L87"><img align="right" style="float:right;" src="https://img.shields.io/badge/-source-cccccc?style=flat-square"></a>

## <kbd>function</kbd> `frame_signature`

```python
frame_signature(df, columns=None)
```

Signature of the values of a dataframe (or of some of its columns). 


---

<a href="https://github.com/ArcticSnow/TopoPyScale/TopoPyScale/provenance.py#L99"><img align="right" style="float:right;" src="https://img.shields.io/badge/-source-cccccc?style=flat-square"></a>

## <kbd>function</kbd> `jsonable`

```python
jsonable(value)
```

A value as JSON data: numbers, strings, lists and dictionaries; arrays and other objects by a signature. 


---

<a href="https://github.com/ArcticSnow/TopoPyScale/TopoPyScale/provenance.py#L119"><img align="right" style="float:right;" src="https://img.shields.io/badge/-source-cccccc?style=flat-square"></a>

## <kbd>function</kbd> `record`

```python
record(step, settings=None, inputs=None)
```

The provenance of an output: step, its version, settings and input signatures. 


---

<a href="https://github.com/ArcticSnow/TopoPyScale/TopoPyScale/provenance.py#L125"><img align="right" style="float:right;" src="https://img.shields.io/badge/-source-cccccc?style=flat-square"></a>

## <kbd>function</kbd> `dumps`

```python
dumps(rec)
```






---

<a href="https://github.com/ArcticSnow/TopoPyScale/TopoPyScale/provenance.py#L129"><img align="right" style="float:right;" src="https://img.shields.io/badge/-source-cccccc?style=flat-square"></a>

## <kbd>function</kbd> `loads`

```python
loads(text)
```

A record from its JSON text; None if there is none (outputs of TopoPyScale 1.1 and earlier). 


---

<a href="https://github.com/ArcticSnow/TopoPyScale/TopoPyScale/provenance.py#L139"><img align="right" style="float:right;" src="https://img.shields.io/badge/-source-cccccc?style=flat-square"></a>

## <kbd>function</kbd> `signature`

```python
signature(rec)
```

Short signature of a record, used as the input signature of the steps after it. 


---

<a href="https://github.com/ArcticSnow/TopoPyScale/TopoPyScale/provenance.py#L152"><img align="right" style="float:right;" src="https://img.shields.io/badge/-source-cccccc?style=flat-square"></a>

## <kbd>function</kbd> `changes`

```python
changes(saved, expected)
```

What differs between the record of an output and the record its step would write now. 



**Returns:**
 
 - <b>`list`</b>:  one line per difference ('settings.n_clusters: 15 -> 30', 'input dem changed', ...), empty if the  output is up to date. None if the output has no record. 


---

<a href="https://github.com/ArcticSnow/TopoPyScale/TopoPyScale/provenance.py#L183"><img align="right" style="float:right;" src="https://img.shields.io/badge/-source-cccccc?style=flat-square"></a>

## <kbd>function</kbd> `read_zarr_attr`

```python
read_zarr_attr(store)
```

Record stored in the root attributes of a zarr store, None if none. 


---

<a href="https://github.com/ArcticSnow/TopoPyScale/TopoPyScale/provenance.py#L189"><img align="right" style="float:right;" src="https://img.shields.io/badge/-source-cccccc?style=flat-square"></a>

## <kbd>function</kbd> `write_zarr_attr`

```python
write_zarr_attr(store, rec)
```

Store a record in the root attributes of a zarr store, keeping its consolidated metadata up to date. 




---

_This file was automatically generated via [lazydocs](https://github.com/ml-tooling/lazydocs)._
