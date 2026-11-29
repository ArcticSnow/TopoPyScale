<!-- markdownlint-disable -->

<a href="https://github.com/ArcticSnow/TopoPyScale/TopoPyScale/provenance.py#L0"><img align="right" style="float:right;" src="https://img.shields.io/badge/-source-cccccc?style=flat-square"></a>

# <kbd>module</kbd> `TopoPyScale.provenance`
What each output of a project was made from: the settings and the input files of the step that wrote it. A step reuses its output only if these are unchanged, and says what changed otherwise. The record is stored in the output itself (attribute topopyscale_provenance of ds_param.nc, df_centroids.pck, da_horizon.nc and the zarr store of the downscaled points), so it follows the file when it is copied. 

Each step has a version (STEP_VERSIONS), raised when its computation changes, so that outputs of an earlier computation are recomputed. 

Each record also holds the software that made the output (software(): TopoPyScale version, git commit, Python and the versions of the main packages). It is for reproducing the outputs, and is not compared: an output made by another version of a package is reused. outputs/reproduce.yml (reproduce.py) gathers it with the complete configuration of the project. 

S. Filhol, J. Fiddes and contributors 

**Global Variables**
---------------
- **ATTR**
- **STEP_VERSIONS**
- **PACKAGES**
- **REPOSITORY**
- **TIME_STEPS**

---

<a href="https://github.com/ArcticSnow/TopoPyScale/TopoPyScale/provenance.py#L35"><img align="right" style="float:right;" src="https://img.shields.io/badge/-source-cccccc?style=flat-square"></a>

## <kbd>function</kbd> `file_signature`

```python
file_signature(path, chunk=4194304)
```

sha256 of the content of a file (cached for the same size and modification time), None if no file. 


---

<a href="https://github.com/ArcticSnow/TopoPyScale/TopoPyScale/provenance.py#L58"><img align="right" style="float:right;" src="https://img.shields.io/badge/-source-cccccc?style=flat-square"></a>

## <kbd>function</kbd> `directory_signature`

```python
directory_signature(path)
```

Signature of the metadata files of a folder: the zarr.json files of a zarr store (zarr v3), or its .zarray, .zattrs, .zgroup and .zmetadata files (zarr v2). They hold the shapes, chunks and attributes of the arrays: a store extended in time or rewritten with other variables gets another signature. 


---

<a href="https://github.com/ArcticSnow/TopoPyScale/TopoPyScale/provenance.py#L72"><img align="right" style="float:right;" src="https://img.shields.io/badge/-source-cccccc?style=flat-square"></a>

## <kbd>function</kbd> `climate_layout`

```python
climate_layout(store, variables=None)
```

Signature of what a zarr climate store holds, apart from its time steps: its variables (those given, short names, default all) and their attributes, its levels and grid. A store with other variables or another grid gets another signature; its time steps are compared one by one by their write stamps (era5_store.written_stamps). Variables added to the store that a project does not read leave its signature. 


---

<a href="https://github.com/ArcticSnow/TopoPyScale/TopoPyScale/provenance.py#L99"><img align="right" style="float:right;" src="https://img.shields.io/badge/-source-cccccc?style=flat-square"></a>

## <kbd>function</kbd> `frame_signature`

```python
frame_signature(df, columns=None)
```

Signature of the values of a dataframe (or of some of its columns). 


---

<a href="https://github.com/ArcticSnow/TopoPyScale/TopoPyScale/provenance.py#L111"><img align="right" style="float:right;" src="https://img.shields.io/badge/-source-cccccc?style=flat-square"></a>

## <kbd>function</kbd> `jsonable`

```python
jsonable(value)
```

A value as JSON data: numbers, strings, lists and dictionaries; arrays and other objects by a signature. 


---

<a href="https://github.com/ArcticSnow/TopoPyScale/TopoPyScale/provenance.py#L131"><img align="right" style="float:right;" src="https://img.shields.io/badge/-source-cccccc?style=flat-square"></a>

## <kbd>function</kbd> `record`

```python
record(step, settings=None, inputs=None)
```

The provenance of an output: step, its version, settings, input signatures, and the software (not compared). 


---

<a href="https://github.com/ArcticSnow/TopoPyScale/TopoPyScale/provenance.py#L137"><img align="right" style="float:right;" src="https://img.shields.io/badge/-source-cccccc?style=flat-square"></a>

## <kbd>function</kbd> `dumps`

```python
dumps(rec)
```






---

<a href="https://github.com/ArcticSnow/TopoPyScale/TopoPyScale/provenance.py#L150"><img align="right" style="float:right;" src="https://img.shields.io/badge/-source-cccccc?style=flat-square"></a>

## <kbd>function</kbd> `same`

```python
same(a, b)
```

Whether two records are the same, apart from the software that made them. 


---

<a href="https://github.com/ArcticSnow/TopoPyScale/TopoPyScale/provenance.py#L226"><img align="right" style="float:right;" src="https://img.shields.io/badge/-source-cccccc?style=flat-square"></a>

## <kbd>function</kbd> `software_label`

```python
software_label(sw)
```

Short label of the software of a record: '1.2.0 (3f2a9c1)', '1.2.0 (3f2a9c1, modified)'. 


---

<a href="https://github.com/ArcticSnow/TopoPyScale/TopoPyScale/provenance.py#L236"><img align="right" style="float:right;" src="https://img.shields.io/badge/-source-cccccc?style=flat-square"></a>

## <kbd>function</kbd> `install_command`

```python
install_command(sw)
```

pip command installing the TopoPyScale of a software record. 


---

<a href="https://github.com/ArcticSnow/TopoPyScale/TopoPyScale/provenance.py#L247"><img align="right" style="float:right;" src="https://img.shields.io/badge/-source-cccccc?style=flat-square"></a>

## <kbd>function</kbd> `software_changes`

```python
software_changes(saved, current=None)
```

How the software of a record differs from the one running now (TopoPyScale version, commit, local changes), one line per difference; [] if the same or unknown. 


---

<a href="https://github.com/ArcticSnow/TopoPyScale/TopoPyScale/provenance.py#L267"><img align="right" style="float:right;" src="https://img.shields.io/badge/-source-cccccc?style=flat-square"></a>

## <kbd>function</kbd> `loads`

```python
loads(text)
```

A record from its JSON text; None if there is none (outputs of TopoPyScale 1.1 and earlier). 


---

<a href="https://github.com/ArcticSnow/TopoPyScale/TopoPyScale/provenance.py#L277"><img align="right" style="float:right;" src="https://img.shields.io/badge/-source-cccccc?style=flat-square"></a>

## <kbd>function</kbd> `signature`

```python
signature(rec)
```

Short signature of a record (without its software), used as the input signature of the steps after it. 


---

<a href="https://github.com/ArcticSnow/TopoPyScale/TopoPyScale/provenance.py#L290"><img align="right" style="float:right;" src="https://img.shields.io/badge/-source-cccccc?style=flat-square"></a>

## <kbd>function</kbd> `changes`

```python
changes(saved, expected)
```

What differs between the record of an output and the record its step would write now. 



**Returns:**
 
 - <b>`list`</b>:  one line per difference ('settings.n_clusters: 15 -> 30', 'input dem changed', ...), empty if the  output is up to date. None if the output has no record. 


---

<a href="https://github.com/ArcticSnow/TopoPyScale/TopoPyScale/provenance.py#L324"><img align="right" style="float:right;" src="https://img.shields.io/badge/-source-cccccc?style=flat-square"></a>

## <kbd>function</kbd> `read_zarr_attr`

```python
read_zarr_attr(store, key='topopyscale_provenance')
```

JSON stored in a root attribute of a zarr store (default: the provenance record), None if none. 


---

<a href="https://github.com/ArcticSnow/TopoPyScale/TopoPyScale/provenance.py#L330"><img align="right" style="float:right;" src="https://img.shields.io/badge/-source-cccccc?style=flat-square"></a>

## <kbd>function</kbd> `write_zarr_attr`

```python
write_zarr_attr(store, rec, key='topopyscale_provenance')
```

Store JSON in a root attribute of a zarr store, keeping its consolidated metadata up to date. 


---

<a href="https://github.com/ArcticSnow/TopoPyScale/TopoPyScale/provenance.py#L344"><img align="right" style="float:right;" src="https://img.shields.io/badge/-source-cccccc?style=flat-square"></a>

## <kbd>function</kbd> `encode_steps`

```python
encode_steps(done, stamps)
```

The time steps of a store already computed, as runs [first, last + 1, stamp] of consecutive steps computed from climate data with the same write stamp (see era5_store.written_stamps). 


---

<a href="https://github.com/ArcticSnow/TopoPyScale/TopoPyScale/provenance.py#L364"><img align="right" style="float:right;" src="https://img.shields.io/badge/-source-cccccc?style=flat-square"></a>

## <kbd>function</kbd> `decode_steps`

```python
decode_steps(runs, n)
```

Arrays done (bool) and stamps (uint64) of n time steps from the runs of encode_steps(). 


---

<a href="https://github.com/ArcticSnow/TopoPyScale/TopoPyScale/provenance.py#L375"><img align="right" style="float:right;" src="https://img.shields.io/badge/-source-cccccc?style=flat-square"></a>

## <kbd>function</kbd> `ranges`

```python
ranges(mask)
```

Runs [first, last + 1) of the True values of a boolean array. 


