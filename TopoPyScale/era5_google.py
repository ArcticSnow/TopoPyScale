"""
ERA5 from Google's public archive (ARCO-ERA5, bucket gcp-public-data-arco-era5), read anonymously: no account, no
key, no queue.

The archive keeps the files ERA5 was copied from, one netCDF file per day, variable and pressure level:

    raw/date-variable-pressure_level/YYYY/MM/DD/<variable>/<level>.nc
    raw/date-variable-single_level/YYYY/MM/DD/<variable>/surface.nc

global fields on the 0.25 deg grid (longitudes 0..360), hourly, under the CDS variable names. The zarr stores of the
same archive ('ar') hold one chunk per hour over the whole globe, so a small domain would read them whole: they are
not used.

Only the rows of the box are transferred. Files written up to mid-2026 are netCDF-3, which is not chunked: their
header is parsed here and the rows of the box are read with HTTP range requests, nrows x 1440 values per hour instead
of the global field. Later files are netCDF-4 (HDF5), read with h5netcdf, which transfers the chunks holding the box.
A file of another layout is read whole (logged).

Each day and stream is written to a file with the variables and layout of the CDS files, then read into the store by
era5_store, as for the CDS and NCAR GDEX (see fetch_era5.fetch_era5_to_zarr).

S. Filhol, J. Fiddes and contributors
"""
import io
import os
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

from TopoPyScale import era5_store as es

import logging
logger = logging.getLogger(__name__)

GOOGLE_ROOT = 'https://storage.googleapis.com/gcp-public-data-arco-era5/raw'
FILE_THREADS = 8          # files of a day read at the same time by a worker
HEADER_BYTES = 1 << 14    # first read of a file: its netCDF-3 header, or the HDF5 signature
HDF5_BLOCK = 1 << 20      # bytes per request reading netCDF-4 files
# netCDF-C and HDF5 are not thread safe: files are opened and read by one thread of a worker at a time (the
# netCDF-3 files of the archive are read by range requests in Python, in parallel)
_LOCK = threading.Lock()
# CDS variables the archive does not hold, with what to do instead
MISSING = {es.FDIR: 'set toposcale.direct_diffuse to an option other than era5, or use cds or gdex'}


def google_root(root=None):
    """
    Root of the raw files: root if given (a folder, an http(s) URL, or gs://bucket/path, read over HTTPS without
    credentials), else the public bucket.
    """
    root = str(root or GOOGLE_ROOT).rstrip('/')
    if root.startswith('gs://'):
        root = 'https://storage.googleapis.com/' + root[len('gs://'):]
    return root


def file_path(root, day, variable, level=None):
    """Raw file of a day and variable (CDS name), at a pressure level [hPa] or at the surface (level None)."""
    day = pd.Timestamp(day)
    if level is None:
        return f'{root}/date-variable-single_level/{day:%Y/%m/%d}/{variable}/surface.nc'
    return f'{root}/date-variable-pressure_level/{day:%Y/%m/%d}/{variable}/{int(level)}.nc'


def _is_remote(path):
    return str(path).startswith(('http://', 'https://'))


def _filesystem(url):
    try:
        import aiohttp  # noqa: F401
        import fsspec
    except ImportError:
        raise ImportError('Reading the Google archive over HTTPS needs fsspec and aiohttp: pip install fsspec aiohttp')
    return fsspec.core.url_to_fs(url)[0]


# ---------------------------------------------------------------------------------------------------------------
# netCDF-3 header (classic CDF-1 and 64-bit offset CDF-2 formats, big endian), to read the rows of a box

_NC_DTYPES = {1: 'i1', 2: 'S1', 3: 'i2', 4: 'i4', 5: 'f4', 6: 'f8'}
_DIMENSION, _VARIABLE, _ATTRIBUTE = 10, 11, 12


class _Short(Exception):
    """The header goes beyond the bytes read."""


def _pad4(n):
    return n + (-n % 4)


class Classic:
    """
    Header of a netCDF-3 file, classic (CDF-1) or 64-bit offset (CDF-2): dimensions, global attributes, and for each
    variable its dimensions, shape, dtype, attributes and data offset, with the size of a record.

    Args:
        buf (bytes): the start of the file, long enough to hold the header (else _Short is raised)
    """

    def __init__(self, buf):
        if buf[:3] != b'CDF' or buf[3:4] not in (b'\x01', b'\x02'):
            raise ValueError('not a classic or 64-bit offset netCDF-3 file')
        self._buf, self._pos = buf, 4
        self._offset_size = 4 if buf[3] == 1 else 8
        self.numrecs = self._uint()
        if self.numrecs == 0xFFFFFFFF:
            raise ValueError('netCDF-3 file being written (streaming record count)')
        self.dims = self._list(_DIMENSION, lambda: (self._name(), self._uint()))
        self.attrs = dict(self._list(_ATTRIBUTE, self._attr))
        self.vars = dict(self._list(_VARIABLE, self._var))
        # records hold the slabs of all record variables, each padded to 4 bytes unless there is only one
        slabs = [v['slab'] for v in self.vars.values() if v['record']]
        self.recsize = slabs[0] if len(slabs) == 1 else sum(_pad4(s) for s in slabs)

    def _take(self, n):
        if self._pos + n > len(self._buf):
            raise _Short()
        out = self._buf[self._pos:self._pos + n]
        self._pos += n
        return out

    def _uint(self, size=4):
        return int.from_bytes(self._take(size), 'big')

    def _name(self):
        n = self._uint()
        name = self._take(n).decode('utf-8')
        self._take(-n % 4)
        return name

    def _list(self, tag, item):
        kind, n = self._uint(), self._uint()
        if kind == 0 and n == 0:
            return []
        if kind != tag:
            raise ValueError('malformed netCDF-3 header')
        return [item() for _ in range(n)]

    def _dtype(self):
        code = self._uint()
        if code not in _NC_DTYPES:
            raise ValueError(f'netCDF-3 type {code} not supported')
        return np.dtype('>' + _NC_DTYPES[code])

    def _attr(self):
        name, dtype, n = self._name(), self._dtype(), self._uint()
        raw = self._take(n * dtype.itemsize)
        self._take(-(n * dtype.itemsize) % 4)
        if dtype.kind == 'S':
            return name, raw.decode('utf-8', 'replace').rstrip('\x00')
        values = np.frombuffer(raw, dtype).astype(dtype.newbyteorder('='))
        return name, values[0] if n == 1 else values

    def _var(self):
        name = self._name()
        dimids = [self._uint() for _ in range(self._uint())]
        attrs = dict(self._list(_ATTRIBUTE, self._attr))
        dtype = self._dtype()
        self._uint()                      # vsize: recomputed below, it saturates for large variables
        begin = self._uint(self._offset_size)
        dims = [self.dims[i][0] for i in dimids]
        shape = [self.dims[i][1] for i in dimids]
        record = bool(dimids) and shape[0] == 0
        if record:
            shape[0] = self.numrecs
        slab = int(np.prod(shape[1:] if record else shape, dtype=np.int64)) * dtype.itemsize
        return name, dict(dims=dims, shape=shape, dtype=dtype, attrs=attrs, begin=begin, record=record, slab=slab)

    def offset(self, name, index):
        """Byte offset of the element of variable name at index (one integer per dimension)."""
        v = self.vars[name]
        item = v['dtype'].itemsize
        if v['record']:
            inner = int(np.ravel_multi_index(index[1:], v['shape'][1:])) if len(index) > 1 else 0
            return v['begin'] + index[0] * self.recsize + inner * item
        return v['begin'] + (int(np.ravel_multi_index(index, v['shape'])) if index else 0) * item


def _ranges(fs, url, ranges):
    """Bytes of the [start, stop) ranges of url, requested together."""
    if not ranges:
        return []
    starts, stops = (list(x) for x in zip(*ranges))
    out = fs.cat_ranges([url] * len(ranges), starts, stops)
    for data, (a, b) in zip(out, ranges):
        if isinstance(data, Exception):
            raise data
        if len(data) != b - a:
            raise ValueError(f'{len(data)} bytes received for a range of {b - a}: the server ignores range requests')
    return out


def _coordinates(fs, url, head, names):
    """All the values of variables (coordinates), requested together: one range per variable, or per record."""
    ranges, parts = [], []
    for name in names:
        v = head.vars[name]
        if v['record']:
            rest = (0,) * (len(v['shape']) - 1)
            starts = [head.offset(name, (r,) + rest) for r in range(v['shape'][0])]
            ranges += [(s, s + v['slab']) for s in starts]
        else:
            size = int(np.prod(v['shape'], dtype=np.int64)) * v['dtype'].itemsize
            ranges.append((v['begin'], v['begin'] + size))
        parts.append(len(ranges))
    data = _ranges(fs, url, ranges)
    out, first = {}, 0
    for name, last in zip(names, parts):
        v = head.vars[name]
        out[name] = np.frombuffer(b''.join(data[first:last]), v['dtype']).reshape(v['shape'])
        first = last
    return out


def _decode(name, dims, values, attrs):
    """Values decoded as xarray reads them (scale_factor, add_offset, _FillValue, time units)."""
    ds = xr.Dataset({name: (dims, values.astype(values.dtype.newbyteorder('=')), dict(attrs))})
    return xr.decode_cf(ds)[name]


def _read_classic(fs, url, head, box, times):
    """Field of a netCDF-3 file on the rows of the box, at times (or the first time step, without time, if None)."""
    lat_name, lon_name = 'latitude', 'longitude'
    time_name = next((t for t in ('valid_time', 'time') if t in head.vars), None)
    if lat_name not in head.vars or lon_name not in head.vars or time_name is None:
        raise ValueError(f'coordinates not found in {list(head.vars)}')
    dim_names = {d for d, _ in head.dims}
    fields = [n for n, v in head.vars.items() if n not in dim_names and v['dims'][-2:] == [lat_name, lon_name]]
    if len(fields) != 1:
        raise ValueError(f'expected one field, found {fields}')
    name = fields[0]
    v = head.vars[name]
    if v['dims'][0] != time_name or any(s != 1 for s in v['shape'][1:-2]):
        raise ValueError(f'{name} has dimensions {v["dims"]} {v["shape"]}')
    coords = _coordinates(fs, url, head, [lat_name, lon_name, time_name])
    lat, lon, time = (_decode(n, (n,), coords[n], head.vars[n]['attrs']) for n in (lat_name, lon_name, time_name))
    lat, lon = lat.values, lon.values
    latN, latS = box[0], box[1]
    rows = np.flatnonzero((lat <= latN + 1e-6) & (lat >= latS - 1e-6))
    if rows.size == 0:
        raise KeyError(f'{url}: no latitude of the box')
    r0, r1 = rows.min(), rows.max() + 1
    if times is None:
        steps = np.array([0])
    else:
        steps = pd.DatetimeIndex(time.values).get_indexer(pd.DatetimeIndex(times))
        if (steps < 0).any():
            raise KeyError(f'{url} has no time step {pd.DatetimeIndex(times)[steps < 0][0]}')
    nlon, item = v['shape'][-1], v['dtype'].itemsize
    extra = (0,) * (len(v['shape']) - 3)
    starts = [head.offset(name, (int(t),) + extra + (int(r0), 0)) for t in steps]
    data = _ranges(fs, url, [(s, s + (r1 - r0) * nlon * item) for s in starts])
    values = np.frombuffer(b''.join(data), v['dtype']).reshape(len(steps), r1 - r0, nlon)
    da = _decode(name, ('time', 'latitude', 'longitude'), values, v['attrs'])
    da = da.assign_coords(time=time.values[steps], latitude=lat[r0:r1], longitude=lon)
    return da.isel(time=0, drop=True) if times is None else da


# ---------------------------------------------------------------------------------------------------------------
# reading a field

def _select(ds, box, times):
    """The field of a raw file, standardized, at times (or the first time step, without time, if None), on the box."""
    ds = es.standardize(ds)
    fields = [v for v in ds.data_vars if {'latitude', 'longitude'} <= set(ds[v].dims)]
    if len(fields) != 1:
        raise ValueError(f'expected one field, found {fields}')
    da = ds[fields[0]]
    for dim in [d for d in da.dims if d not in ('time', 'latitude', 'longitude')]:
        if da.sizes[dim] != 1:
            raise ValueError(f'{fields[0]}: dimension {dim} of size {da.sizes[dim]}')
        da = da.isel({dim: 0}, drop=True)
    if times is None:
        da = da.isel(time=0, drop=True) if 'time' in da.dims else da
    else:
        missing = pd.DatetimeIndex(times).difference(pd.DatetimeIndex(da.time.values))
        if len(missing):
            raise KeyError(f'no time step {missing[0]}')
        da = da.sel(time=pd.DatetimeIndex(times))
    return es.subset_box(da, *box).load()


def read_field(url, box, times=None):
    """
    Field of a raw file (path or URL) on the box (latN, latS, lonW, lonE), at times (DatetimeIndex), or at the first
    time step without the time dimension if times is None: DataArray (time, latitude, longitude), latitudes
    descending, longitudes -180..180 ascending.
    """
    try:
        if not _is_remote(url):
            with _LOCK, xr.open_dataset(url) as ds:
                return _select(ds, box, times)
        fs = _filesystem(url)
        start = fs.cat_file(url, start=0, end=HEADER_BYTES)
        if start[:4] == b'\x89HDF':
            with _LOCK, fs.open(url, 'rb', block_size=HDF5_BLOCK) as f, xr.open_dataset(f, engine='h5netcdf') as ds:
                return _select(ds, box, times)
        if start[:3] == b'CDF':
            try:
                head = _classic_header(fs, url, start)
                return es.subset_box(_read_classic(fs, url, head, box, times), *box).load()
            except ValueError as e:
                logger.warning(f'     {url}: {e}. Reading the whole file')
        else:
            logger.warning(f'     {url}: unknown format, reading the whole file')
        data = fs.cat_file(url)
        with _LOCK, xr.open_dataset(io.BytesIO(data)) as ds:
            return _select(ds, box, times)
    except FileNotFoundError as e:
        raise FileNotFoundError(f'{url} not found: the archive does not hold this day (ERA5T is added about a week '
                                f'after the date), variable or level') from e
    except KeyError as e:
        raise KeyError(f'{url}: {e.args[0] if e.args else e}') from e


def _classic_header(fs, url, start):
    size = len(start)
    while True:
        try:
            return Classic(start)
        except _Short:
            if len(start) < size:
                raise ValueError('truncated netCDF-3 header')
            size *= 8
            start = fs.cat_file(url, start=0, end=size)


# ---------------------------------------------------------------------------------------------------------------
# files of the CDS layout, read into the store by era5_store

def write_day(root, kind, day, step, box, plevels, variables, target, acc_hours=1, threads=FILE_THREADS):
    """
    Write the file of one day and stream ('plev' or 'surf') to target, with the variables and layout of the CDS
    files. With acc_hours > 1, the accumulated fields are read at every hour of the windows of acc_hours hours ending
    at the time steps (from the previous day), to be summed by era5_store.

    Args:
        root (str): root of the raw files (google_root())
        kind (str): 'plev' or 'surf'
        day: the day
        step (str): '1h', '3h' or '6h'
        box (tuple): latN, latS, lonW, lonE
        plevels (list): pressure levels [hPa]
        variables (list): CDS names
        target (Path): file to write
        acc_hours (int): hours summed in each time step of the accumulated fields
        threads (int): files read at the same time
    """
    times = pd.date_range(pd.Timestamp(day).normalize(), periods=24, freq='1h')[::es.STEP_HOURS[step]]
    acc = set(es.accumulated_names(variables)) if kind == 'surf' and acc_hours > 1 else set()
    acc_times = pd.DatetimeIndex(np.unique(es.window_hours(times, acc_hours).ravel())) if acc else times
    jobs = []           # variable, level, file, time steps
    for v in variables:
        t = acc_times if v in acc else times
        for d in t.normalize().unique():
            tt = t[t.normalize() == d]
            for p in (plevels if kind == 'plev' else [None]):
                jobs.append((v, p, file_path(root, d, v, p), tt))
    with ThreadPoolExecutor(max(1, min(threads, len(jobs)))) as pool:
        fields = list(pool.map(lambda j: read_field(j[2], box, j[3]), jobs))
    parts = {}
    for (v, p, _, _), da in zip(jobs, fields):
        parts.setdefault(v, []).append(da if p is None else da.expand_dims(level=[float(p)]))
    out = []
    for v, das in parts.items():
        dim = 'level' if kind == 'plev' else 'time'
        da = (xr.concat(das, dim=dim) if len(das) > 1 else das[0]).sortby(dim)
        out.append(da.rename(es.SHORT_NAMES.get(v) or da.name or v))
    ds = xr.merge(out, join='outer' if acc else 'exact', combine_attrs='drop_conflicts')
    ds = ds.drop_vars([c for c in ds.coords if c not in ('time', 'level', 'latitude', 'longitude')])
    ds.attrs = {'source': f'ERA5, Google ARCO-ERA5 raw files, {root}'}
    tmp = Path(str(target) + '.part')
    ds.to_netcdf(tmp, encoding={v: {'dtype': 'float32', 'zlib': True, 'complevel': 4} for v in ds.data_vars})
    os.replace(tmp, target)
    return Path(target)


def write_zsurf(root, day, box, target):
    """Write the surface geopotential (static, read on day) to target as z (latitude, longitude)."""
    z = read_field(file_path(root, day, 'geopotential'), box).rename('z')
    tmp = Path(f'{target}.part')
    z.to_dataset().drop_vars([c for c in z.coords if c not in z.dims]).to_netcdf(tmp)
    os.replace(tmp, target)
    return Path(target)


def fetch_task(task, raw_dir, root, area, step, plevels, plev_variables, surf_variables, retries, retry_wait,
               acc_hours=1):
    """Read a task (era5_store.Task) from the archive and write it to raw_dir (runs in a spawned process)."""
    target = Path(raw_dir) / f'{task.key}.nc'
    if target.is_file():
        return [target]
    n, w, s, e = area
    box = (n, s, w, e)

    def get():
        if task.stream == 'zsurf':
            return write_zsurf(root, task.days[0], box, target)
        variables = list(task.variables) or (plev_variables if task.stream == 'plev' else surf_variables)
        return write_day(root, task.stream, task.days[0], step, box, plevels, variables, target, acc_hours)
    return [es.retry(get, retries, retry_wait, fatal=lambda e: isinstance(e, (FileNotFoundError, KeyError,
                                                                                 ValueError)), label=task.key)]


def check_request(product, plev_variables, surf_variables):
    """Raise ValueError for what the archive does not hold."""
    if product not in [None, 'reanalysis']:
        raise ValueError(f'The Google archive holds the ERA5 reanalysis only, not {product}')
    for v in list(plev_variables or []) + list(surf_variables or []):
        if v in MISSING:
            raise ValueError(f'The Google archive has no {v}: {MISSING[v]}')
