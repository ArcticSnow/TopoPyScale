<!-- markdownlint-disable -->

<a href="https://github.com/ArcticSnow/TopoPyScale/TopoPyScale/era5_google.py#L0"><img align="right" style="float:right;" src="https://img.shields.io/badge/-source-cccccc?style=flat-square"></a>

# <kbd>module</kbd> `TopoPyScale.era5_google`
ERA5 from Google's public archive (ARCO-ERA5, bucket gcp-public-data-arco-era5), read anonymously: no account, no key, no queue. 

The archive keeps the files ERA5 was copied from, one netCDF file per day, variable and pressure level: 

 raw/date-variable-pressure_level/YYYY/MM/DD/<variable>/<level>.nc  raw/date-variable-single_level/YYYY/MM/DD/<variable>/surface.nc 

global fields on the 0.25 deg grid (longitudes 0..360), hourly, under the CDS variable names. The zarr stores of the same archive ('ar') hold one chunk per hour over the whole globe, so a small domain would read them whole: they are not used. 

Only the rows of the box are transferred. Files written up to mid-2026 are netCDF-3, which is not chunked: their header is parsed here and the rows of the box are read with HTTP range requests, nrows x 1440 values per hour instead of the global field. Later files are netCDF-4 (HDF5), read with h5netcdf, which transfers the chunks holding the box. A file of another layout is read whole (logged). 

Each day and stream is written to a file with the variables and layout of the CDS files, then read into the store by era5_store, as for the CDS and NCAR GDEX (see fetch_era5.fetch_era5_to_zarr). 

S. Filhol, J. Fiddes and contributors 

**Global Variables**
---------------
- **GOOGLE_ROOT**
- **FILE_THREADS**
- **HEADER_BYTES**
- **HDF5_BLOCK**
- **MISSING**

---

<a href="https://github.com/ArcticSnow/TopoPyScale/TopoPyScale/era5_google.py#L50"><img align="right" style="float:right;" src="https://img.shields.io/badge/-source-cccccc?style=flat-square"></a>

## <kbd>function</kbd> `google_root`

```python
google_root(root=None)
```

Root of the raw files: root if given (a folder, an http(s) URL, or gs://bucket/path, read over HTTPS without credentials), else the public bucket. 


---

<a href="https://github.com/ArcticSnow/TopoPyScale/TopoPyScale/era5_google.py#L61"><img align="right" style="float:right;" src="https://img.shields.io/badge/-source-cccccc?style=flat-square"></a>

## <kbd>function</kbd> `file_path`

```python
file_path(root, day, variable, level=None)
```

Raw file of a day and variable (CDS name), at a pressure level [hPa] or at the surface (level None). 


---

<a href="https://github.com/ArcticSnow/TopoPyScale/TopoPyScale/era5_google.py#L289"><img align="right" style="float:right;" src="https://img.shields.io/badge/-source-cccccc?style=flat-square"></a>

## <kbd>function</kbd> `read_field`

```python
read_field(url, box, times=None)
```

Field of a raw file (path or URL) on the box (latN, latS, lonW, lonE), at times (DatetimeIndex), or at the first time step without the time dimension if times is None: DataArray (time, latitude, longitude), latitudes descending, longitudes -180..180 ascending. 


---

<a href="https://github.com/ArcticSnow/TopoPyScale/TopoPyScale/era5_google.py#L337"><img align="right" style="float:right;" src="https://img.shields.io/badge/-source-cccccc?style=flat-square"></a>

## <kbd>function</kbd> `write_day`

```python
write_day(
    root,
    kind,
    day,
    step,
    box,
    plevels,
    variables,
    target,
    acc_hours=1,
    threads=8
)
```

Write the file of one day and stream ('plev' or 'surf') to target, with the variables and layout of the CDS files. With acc_hours > 1, the accumulated fields are read at every hour of the windows of acc_hours hours ending at the time steps (from the previous day), to be summed by era5_store. 



**Args:**
 
 - <b>`root`</b> (str):  root of the raw files (google_root()) 
 - <b>`kind`</b> (str):  'plev' or 'surf' 
 - <b>`day`</b>:  the day 
 - <b>`step`</b> (str):  '1h', '3h' or '6h' 
 - <b>`box`</b> (tuple):  latN, latS, lonW, lonE 
 - <b>`plevels`</b> (list):  pressure levels [hPa] 
 - <b>`variables`</b> (list):  CDS names 
 - <b>`target`</b> (Path):  file to write 
 - <b>`acc_hours`</b> (int):  hours summed in each time step of the accumulated fields 
 - <b>`threads`</b> (int):  files read at the same time 


---

<a href="https://github.com/ArcticSnow/TopoPyScale/TopoPyScale/era5_google.py#L384"><img align="right" style="float:right;" src="https://img.shields.io/badge/-source-cccccc?style=flat-square"></a>

## <kbd>function</kbd> `write_zsurf`

```python
write_zsurf(root, day, box, target)
```

Write the surface geopotential (static, read on day) to target as z (latitude, longitude). 


---

<a href="https://github.com/ArcticSnow/TopoPyScale/TopoPyScale/era5_google.py#L393"><img align="right" style="float:right;" src="https://img.shields.io/badge/-source-cccccc?style=flat-square"></a>

## <kbd>function</kbd> `fetch_task`

```python
fetch_task(
    task,
    raw_dir,
    root,
    area,
    step,
    plevels,
    plev_variables,
    surf_variables,
    retries,
    retry_wait,
    acc_hours=1
)
```

Read a task (era5_store.Task) from the archive and write it to raw_dir (runs in a spawned process). 


---

<a href="https://github.com/ArcticSnow/TopoPyScale/TopoPyScale/era5_google.py#L411"><img align="right" style="float:right;" src="https://img.shields.io/badge/-source-cccccc?style=flat-square"></a>

## <kbd>function</kbd> `check_request`

```python
check_request(product, plev_variables, surf_variables)
```

Raise ValueError for what the archive does not hold. 


---

<a href="https://github.com/ArcticSnow/TopoPyScale/TopoPyScale/era5_google.py#L97"><img align="right" style="float:right;" src="https://img.shields.io/badge/-source-cccccc?style=flat-square"></a>

## <kbd>class</kbd> `Classic`
Header of a netCDF-3 file, classic (CDF-1) or 64-bit offset (CDF-2): dimensions, global attributes, and for each variable its dimensions, shape, dtype, attributes and data offset, with the size of a record. 



**Args:**
 
 - <b>`buf`</b> (bytes):  the start of the file, long enough to hold the header (else _Short is raised) 

<a href="https://github.com/ArcticSnow/TopoPyScale/TopoPyScale/era5_google.py#L106"><img align="right" style="float:right;" src="https://img.shields.io/badge/-source-cccccc?style=flat-square"></a>

### <kbd>method</kbd> `Classic.__init__`

```python
__init__(buf)
```








---

<a href="https://github.com/ArcticSnow/TopoPyScale/TopoPyScale/era5_google.py#L175"><img align="right" style="float:right;" src="https://img.shields.io/badge/-source-cccccc?style=flat-square"></a>

### <kbd>method</kbd> `Classic.offset`

```python
offset(name, index)
```

Byte offset of the element of variable name at index (one integer per dimension). 


