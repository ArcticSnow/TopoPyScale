"""
What each output of a project was made from: the settings and the input files of the step that wrote it. A step
reuses its output only if these are unchanged, and says what changed otherwise. The record is stored in the output
itself (attribute topopyscale_provenance of ds_param.nc, df_centroids.pck, da_horizon.nc and the zarr store of the
downscaled points), so it follows the file when it is copied.

Each step has a version (STEP_VERSIONS), raised when its computation changes, so that outputs of an earlier
computation are recomputed.

S. Filhol, J. Fiddes and contributors
"""
import datetime
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

ATTR = 'topopyscale_provenance'
STEP_VERSIONS = {'dem_param': 1, 'sampling': 1, 'horizons': 1, 'downscaling': 1, 'export': 1}
_FILE_CACHE = {}


def file_signature(path, chunk=2 ** 22):
    """sha256 of the content of a file (cached for the same size and modification time), None if no file."""
    if path in (None, '', {}):
        return None
    path = Path(path)
    if path.is_dir():
        return directory_signature(path)
    if not path.is_file():
        return None
    stat = path.stat()
    key = (str(path.resolve()), stat.st_size, stat.st_mtime_ns)
    if key not in _FILE_CACHE:
        h = hashlib.sha256()
        with open(path, 'rb') as f:
            for block in iter(lambda: f.read(chunk), b''):
                h.update(block)
        _FILE_CACHE[key] = h.hexdigest()[:16]
    return _FILE_CACHE[key]


_METADATA = ('.zarray', '.zattrs', '.zgroup', '.zmetadata')


def directory_signature(path):
    """
    Signature of the metadata files of a folder: the zarr.json files of a zarr store (zarr v3), or its .zarray,
    .zattrs, .zgroup and .zmetadata files (zarr v2). They hold the shapes, chunks and attributes of the arrays: a
    store extended in time or rewritten with other variables gets another signature.
    """
    path = Path(path)
    h = hashlib.sha256()
    for f in sorted(f for f in path.rglob('*') if f.is_file() and (f.suffix == '.json' or f.name in _METADATA)):
        h.update(str(f.relative_to(path)).encode())
        h.update(f.read_bytes())
    return h.hexdigest()[:16]


def climate_layout(store, variables=None):
    """
    Signature of what a zarr climate store holds, apart from its time steps: its variables (those given, short
    names, default all) and their attributes, its levels and grid. A store with other variables or another grid
    gets another signature; its time steps are compared one by one by their write stamps
    (era5_store.written_stamps). Variables added to the store that a project does not read leave its signature.
    """
    import xarray as xr
    store = Path(store)
    if not store.exists():
        return None
    h = hashlib.sha256()
    with xr.open_zarr(str(store), consolidated=None) as ds:
        names = [v for v in ds.data_vars if not str(v).startswith(('filled_', 'written'))]
        if variables is not None:
            names = [v for v in names if v in set(variables)] + [f'absent:{v}' for v in variables if v not in ds]
        for v in sorted(names):
            if v.startswith('absent:'):
                h.update(v.encode())
                continue
            h.update(f'{v}{sorted(ds[v].dims)}{json.dumps(jsonable(dict(ds[v].attrs)))}'.encode())
        for c in ('level', 'latitude', 'longitude'):
            if c in ds.coords:
                h.update(np.asarray(ds[c].values, dtype=float).tobytes())
    return h.hexdigest()[:16]


def frame_signature(df, columns=None):
    """Signature of the values of a dataframe (or of some of its columns)."""
    if df is None:
        return None
    if columns is not None:
        df = df[[c for c in columns if c in df.columns]]
    values = pd.util.hash_pandas_object(df, index=True).values
    h = hashlib.sha256(values.tobytes())
    h.update(','.join(map(str, df.columns)).encode())
    return h.hexdigest()[:16]


def jsonable(value):
    """A value as JSON data: numbers, strings, lists and dictionaries; arrays and other objects by a signature."""
    if isinstance(value, dict):
        return {str(k): jsonable(v) for k, v in sorted(value.items(), key=lambda kv: str(kv[0]))}
    if isinstance(value, (list, tuple)):
        return [jsonable(v) for v in value]
    if isinstance(value, (bool, str, type(None))):
        return value
    if isinstance(value, (int, float, np.integer, np.floating)):
        return value.item() if hasattr(value, 'item') else value
    if isinstance(value, (datetime.date, datetime.datetime, pd.Timestamp)):
        return pd.Timestamp(value).isoformat()
    if isinstance(value, Path):
        return str(value)
    if hasattr(value, 'values') and hasattr(value, 'dims'):        # xarray objects passed as hooks
        arr = np.asarray(value.values)
        return 'array:' + hashlib.sha256(arr.tobytes() + str(arr.shape).encode()).hexdigest()[:16]
    return str(value)


def record(step, settings=None, inputs=None):
    """The provenance of an output: step, its version, settings and input signatures."""
    return {'step': step, 'version': STEP_VERSIONS[step], 'settings': jsonable(settings or {}),
            'inputs': jsonable(inputs or {})}


def dumps(rec):
    return json.dumps(rec, sort_keys=True)


def loads(text):
    """A record from its JSON text; None if there is none (outputs of TopoPyScale 1.1 and earlier)."""
    if not text:
        return None
    try:
        return json.loads(text)
    except (TypeError, ValueError):
        return None


def signature(rec):
    """Short signature of a record, used as the input signature of the steps after it."""
    return None if rec is None else hashlib.sha256(dumps(rec).encode()).hexdigest()[:16]


def _flat(d, prefix=''):
    for k, v in d.items():
        if isinstance(v, dict) and v:
            yield from _flat(v, f'{prefix}{k}.')
        else:
            yield f'{prefix}{k}', v


def changes(saved, expected):
    """
    What differs between the record of an output and the record its step would write now.

    Returns:
        list: one line per difference ('settings.n_clusters: 15 -> 30', 'input dem changed', ...), empty if the
            output is up to date. None if the output has no record.
    """
    if saved is None:
        return None
    out = []
    if saved.get('version') != expected['version']:
        out.append(f'{expected["step"]} computation changed (version {saved.get("version")} -> '
                   f'{expected["version"]})')
    old, new = dict(_flat(saved.get('settings', {}))), dict(_flat(expected['settings']))
    for k in sorted(set(old) | set(new)):
        if old.get(k) != new.get(k):
            out.append(f'{k}: {_short(old.get(k))} -> {_short(new.get(k))}')
    old, new = saved.get('inputs', {}), expected['inputs']
    for k in sorted(set(old) | set(new)):
        if old.get(k) != new.get(k):
            out.append(f'input {k} changed' if k in old and k in new else
                       f'input {k} {"added" if k in new else "removed"}')
    return out


def _short(v, n=40):
    s = json.dumps(v) if not isinstance(v, str) else v
    return s if len(s) <= n else s[:n - 3] + '...'


TIME_STEPS = 'topopyscale_time_steps'


def read_zarr_attr(store, key=ATTR):
    """JSON stored in a root attribute of a zarr store (default: the provenance record), None if none."""
    import zarr
    return loads(zarr.open_group(str(store), mode='r', use_consolidated=False).attrs.get(key))


def write_zarr_attr(store, rec, key=ATTR):
    """Store JSON in a root attribute of a zarr store, keeping its consolidated metadata up to date."""
    import zarr
    consolidated = True
    try:
        zarr.open_group(str(store), mode='r', use_consolidated=True)
    except (ValueError, KeyError, OSError):
        consolidated = False
    zarr.open_group(str(store), mode='a', use_consolidated=False).attrs[key] = dumps(rec)
    if consolidated:
        zarr.consolidate_metadata(str(store))


# ---------------------------------------------------------------------------------------------------- time steps
def encode_steps(done, stamps):
    """
    The time steps of a store already computed, as runs [first, last + 1, stamp] of consecutive steps computed from
    climate data with the same write stamp (see era5_store.written_stamps).
    """
    done = np.asarray(done, dtype=bool)
    stamps = np.asarray(stamps, dtype='uint64')
    runs, i, n = [], 0, done.size
    while i < n:
        if not done[i]:
            i += 1
            continue
        j = i + 1
        while j < n and done[j] and stamps[j] == stamps[i]:
            j += 1
        runs.append([i, j, int(stamps[i])])
        i = j
    return runs


def decode_steps(runs, n):
    """Arrays done (bool) and stamps (uint64) of n time steps from the runs of encode_steps()."""
    done = np.zeros(n, dtype=bool)
    stamps = np.zeros(n, dtype='uint64')
    for i0, i1, stamp in runs or []:
        i0, i1 = max(0, int(i0)), min(n, int(i1))
        done[i0:i1] = True
        stamps[i0:i1] = int(stamp)
    return done, stamps


def ranges(mask):
    """Runs [first, last + 1) of the True values of a boolean array."""
    mask = np.asarray(mask, dtype=bool)
    edges = np.flatnonzero(np.diff(np.concatenate([[0], mask.astype(int), [0]])))
    return [(int(a), int(b)) for a, b in zip(edges[::2], edges[1::2])]
