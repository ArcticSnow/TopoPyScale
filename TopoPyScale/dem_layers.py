"""
Extra layers of the DEM stack (dem.layers): rasters from other sources, such as land cover, glacier outlines, canopy
height or soil type, put on the grid of the DEM in outputs/ds_param.nc next to elevation, slope, aspect and sky view
factor.

    dem:
      layers:
        landcover: {file: inputs/dem/worldcover.tif, kind: categorical, classes: {10: tree cover, 80: water}}
        canopy:    {file: inputs/dem/canopy_height.tif, kind: continuous}

A layer can be in any projection and at any resolution: it is reprojected onto the DEM grid, by the most frequent
class of the cells covered (categorical, 'mode') or their mean (continuous, 'average'), unless resampling is given.
Categorical layers are stored as integers (-1 where the source has no data), continuous ones as floats (NaN).

They are used by name in the clustering: a continuous layer in sampling.toposub.clustering_features, a categorical
one as sampling.toposub.clustering_groups (clusters never mix its classes) or clustering_mask (cells at 1). Each point
gets the value of each layer: for a cluster, the most frequent class and its share of the cluster area
(<name>_share, %), or the mean; for a point of a csv or a DEM cell, the value of its cell.

The layers have their own record in ds_param.nc (attribute topopyscale_layers): adding, changing or removing a layer
redoes that layer only, not the slope or the sky view factor. The clustering is computed again when a layer it uses
changes; the values of the other layers in the points are updated without computing the points again.

S. Filhol, J. Fiddes and contributors
"""
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

from TopoPyScale import provenance as pv

import logging
logger = logging.getLogger(__name__)

ATTR = 'topopyscale_layers'
KINDS = ('categorical', 'continuous')
RESAMPLING = ('nearest', 'bilinear', 'cubic', 'average', 'mode', 'min', 'max', 'med')
DEFAULT_RESAMPLING = {'categorical': 'mode', 'continuous': 'average'}
KEYS = ('file', 'kind', 'resampling', 'band', 'nodata', 'classes')
NODATA = -1
# names a layer cannot take: variables of ds_param.nc and columns of the points
RESERVED = {'x', 'y', 'band', 'spatial_ref', 'elevation', 'slope', 'aspect', 'aspect_cos', 'aspect_sin', 'svf',
            'cluster_labels', 'point_name', 'point_ind', 'mask', 'cluster_group', 'lat', 'lon', 'group', 'weight'}
NAME = re.compile(r'^[A-Za-z_][A-Za-z0-9_]*$')


def check(layers, features=None, groups=None, mask=None):
    """
    Problems of dem.layers and of the toposub keys that name layers, as messages (config_schema).

    Args:
        layers (dict): dem.layers
        features (dict): sampling.toposub.clustering_features
        groups, mask (str): sampling.toposub.clustering_groups and clustering_mask
    """
    if not isinstance(layers, dict):
        return []
    problems, kinds = [], {}
    example = '{file: inputs/dem/landcover.tif, kind: categorical}'
    for name, spec in layers.items():
        key = f'dem.layers.{name}'
        if not NAME.match(str(name)):
            problems.append(f'{key}: a layer name is letters, digits and _, not starting with a digit')
        elif name in RESERVED or str(name).endswith('_share') or str(name).startswith('hori_azi'):
            problems.append(f'{key}: {name!r} is a name TopoPyScale uses: choose another')
        if not isinstance(spec, dict):
            problems.append(f'{key}: expected {example}, not {spec!r}')
            continue
        for k in spec:
            if k not in KEYS:
                problems.append(f'{key}.{k}: unknown key (allowed: {", ".join(KEYS)})')
        if not spec.get('file'):
            problems.append(f'{key}.file: required, e.g. {example}')
        kind = str(spec.get('kind', '')).lower()
        if kind not in KINDS:
            problems.append(f'{key}.kind: {spec.get("kind")!r} is not one of {", ".join(KINDS)} (required)')
        kinds[name] = kind
        if spec.get('resampling') is not None and str(spec['resampling']).lower() not in RESAMPLING:
            problems.append(f'{key}.resampling: {spec["resampling"]!r} is not one of {", ".join(RESAMPLING)}')
        band = spec.get('band')
        if band is not None and (isinstance(band, bool) or not isinstance(band, int) or band < 1):
            problems.append(f'{key}.band: {band!r} is not a band number (1, 2...)')
        if spec.get('classes') is not None and not isinstance(spec['classes'], dict):
            problems.append(f'{key}.classes: expected {{code: label}}, e.g. {{10: tree cover, 80: water}}')
        elif spec.get('classes') and kind == 'continuous':
            problems.append(f'{key}.classes: only for a categorical layer')
    for name in (features or {}):
        if kinds.get(name) == 'categorical':
            problems.append(f'sampling.toposub.clustering_features.{name}: {name} is categorical: k-means would take '
                            f'its codes for numbers. Use it as clustering_groups')
    for key, value in [('clustering_groups', groups), ('clustering_mask', mask)]:
        if isinstance(value, str) and value in kinds and kinds[value] != 'categorical':
            problems.append(f'sampling.toposub.{key}: the layer {value} is {kinds[value]}, a categorical one is needed')
    return problems


def _declared(config):
    """dem.layers of a configuration ({} if none)."""
    dem = getattr(config, 'dem', None)
    return (dem.get('layers') if hasattr(dem, 'get') else None) or {}


def specs(config):
    """The layers of a configuration: {name: dict(file (Path), kind, resampling, band, nodata, classes)}."""
    out = {}
    layers = _declared(config)
    if not layers:
        return out
    root = Path(config.project.directory)
    for name, spec in layers.items():
        spec = dict(spec)
        f = Path(spec['file'])
        if not f.is_absolute():
            f = root / f if (root / f).exists() or not (root / 'inputs' / 'dem' / f).exists() \
                else root / 'inputs' / 'dem' / f
        kind = str(spec['kind']).lower()
        classes = {int(k): str(v) for k, v in (spec.get('classes') or {}).items()}
        out[str(name)] = {'file': f, 'kind': kind, 'resampling': str(spec.get('resampling') or
                                                                     DEFAULT_RESAMPLING[kind]).lower(),
                          'band': int(spec.get('band') or 1), 'nodata': spec.get('nodata'), 'classes': classes}
    return out


def settings(spec):
    """What a layer is made with, but its file."""
    return {'kind': spec['kind'], 'resampling': spec['resampling'], 'band': spec['band'], 'nodata': spec['nodata']}


def record(spec):
    """Provenance of a layer: its settings and the content of its file."""
    if not spec['file'].is_file():
        raise FileNotFoundError(f'Layer file {spec["file"]} not found (dem.layers)')
    return {**settings(spec), 'file': pv.file_signature(spec['file'])}


def used_in_clustering(config):
    """Names of the layers the clustering uses (features, groups, mask)."""
    names = set(_declared(config).keys())
    if not names:
        return []
    t = config.sampling.toposub
    used = {k for k in (t.clustering_features or {}) if k in names}
    used |= {v for v in (t.clustering_groups, t.clustering_mask) if isinstance(v, str) and v in names}
    return sorted(used)


def on_grid(spec, like, epsg):
    """A layer reprojected onto the grid of like (a DataArray (y, x) of ds_param), as a DataArray (y, x)."""
    import rioxarray  # noqa: F401
    from rasterio.enums import Resampling
    src = xr.open_dataarray(spec['file'], engine='rasterio', mask_and_scale=True)
    try:
        if 'band' in src.dims:
            if spec['band'] > src.sizes['band']:
                raise ValueError(f'{spec["file"].name} has {src.sizes["band"]} band(s), not band {spec["band"]}')
            src = src.isel(band=spec['band'] - 1, drop=True)
        src = src.load()
    finally:
        src.close()
    if spec['nodata'] is not None:
        src = src.where(src != spec['nodata'])
    src = src.rio.write_nodata(np.nan, encoded=False)
    target = like.rio.write_crs(f'EPSG:{epsg}').rio.set_spatial_dims(x_dim='x', y_dim='y')
    if src.rio.crs is None:
        if src.shape != target.shape:
            raise ValueError(f'{spec["file"].name} has no projection, and is not on the grid of the DEM')
        logger.info(f'     {spec["file"].name} has no projection: taken on the grid of the DEM')
        out = xr.DataArray(src.values, dims=('y', 'x'), coords={'y': like.y, 'x': like.x})
    else:
        out = src.astype('float64').rio.reproject_match(target, resampling=getattr(Resampling, spec['resampling']),
                                                         nodata=np.nan)
        out = out.assign_coords(x=like.x.values, y=like.y.values)
    values = np.asarray(out.values, dtype='float64')
    if spec['kind'] == 'categorical':
        values = np.where(np.isfinite(values), np.round(values), NODATA).astype('int32')
        attrs = {'layer_kind': 'categorical', 'nodata': NODATA}
        if spec['classes']:
            attrs['classes'] = json.dumps({str(k): v for k, v in spec['classes'].items()})
    else:
        values = values.astype('float32')
        attrs = {'layer_kind': 'continuous'}
    attrs.update(source=spec['file'].name, resampling=spec['resampling'])
    return xr.DataArray(values, dims=('y', 'x'), coords={'y': like.y, 'x': like.x}, attrs=attrs)


def update(ds_param, layers, epsg):
    """
    Add, redo or remove the layers of ds_param so that they are those of layers (specs()): only the layers whose
    settings or file changed are redone.

    Returns:
        (dataset, list of messages): ds_param, and what changed (empty: nothing)
    """
    saved = json.loads(ds_param.attrs.get(ATTR, '{}'))
    expected = {name: record(spec) for name, spec in layers.items()}
    changes = []
    for name in sorted(set(saved) - set(expected)):
        ds_param = ds_param.drop_vars(name, errors='ignore')
        changes.append(f'layer {name} removed')
    like = ds_param['elevation']
    like = like.isel(band=0, drop=True) if 'band' in like.dims else like
    for name, spec in layers.items():
        if name in ds_param and pv.same(saved.get(name), expected[name]):
            continue
        da = on_grid(spec, like, epsg)
        ds_param = ds_param.drop_vars(name, errors='ignore')
        ds_param[name] = da.transpose(*[d for d in like.dims])
        valid = da.values != NODATA if spec['kind'] == 'categorical' else np.isfinite(da.values)
        what = (f'{len(np.unique(da.values[valid]))} classes' if spec['kind'] == 'categorical'
                else f'{np.nanmin(da.values):.4g} to {np.nanmax(da.values):.4g}' if valid.any() else 'no value')
        changes.append(f'layer {name} {"redone" if name in saved else "added"} from {spec["file"].name} '
                       f'({spec["kind"]}, {what}, {100 * valid.mean():.0f}% of the cells with data)')
    if expected:
        ds_param.attrs[ATTR] = pv.dumps(expected)
    else:
        ds_param.attrs.pop(ATTR, None)
    return ds_param, changes


def classes(ds_param, name):
    """Labels of the classes of a categorical layer, {code: label} ({} if none)."""
    text = ds_param[name].attrs.get('classes') if name in ds_param else None
    return {int(k): v for k, v in json.loads(text).items()} if text else {}


def point_values(ds_param, points, names, by_cluster):
    """
    Values of layers for the points: categorical, the most frequent class of the cells of a cluster and its share of
    the cluster area (<name>_share, %, NaN for a point of a csv or a DEM cell); continuous, the mean of the cells.
    Points of a csv or DEM cells take the value of their cell (by_cluster False).

    Args:
        ds_param (dataset): DEM parameters with the layers (and point_ind, the cluster of each cell, if by_cluster)
        points (dataframe): the points (point_ind; x, y)
        names (list): layers
        by_cluster (bool): the points are clusters of the cells (toposub)

    Returns:
        dataframe: one column per layer (and <name>_share per categorical layer), index of points
    """
    out = pd.DataFrame(index=points.index)
    if by_cluster:
        labels = np.asarray(ds_param['point_ind'].transpose('y', 'x').values).ravel().astype('int64')
        keep = labels >= 0
        for name in names:
            v = np.asarray(ds_param[name].transpose('y', 'x').values).ravel()[keep]
            lab = labels[keep]
            if ds_param[name].attrs.get('layer_kind') == 'categorical':
                counts = pd.DataFrame({'p': lab, 'v': v}).groupby(['p', 'v']).size()
                cells = counts.groupby(level='p').sum()
                top = counts.groupby(level='p').idxmax().map(lambda pv_: pv_[1])
                share = 100 * counts.groupby(level='p').max() / cells
                out[name] = points.point_ind.map(top).astype('float64').values
                out[f'{name}_share'] = points.point_ind.map(share).astype('float64').values
            else:
                mean = pd.Series(v.astype('float64')).groupby(lab).mean()
                out[name] = points.point_ind.map(mean).astype('float64').values
    else:
        xs, ys = ds_param.x.values, ds_param.y.values
        ix = np.abs(xs[None, :] - points.x.values[:, None]).argmin(1)
        iy = np.abs(ys[None, :] - points.y.values[:, None]).argmin(1)
        for name in names:
            v = np.asarray(ds_param[name].transpose('y', 'x').values)[iy, ix]
            out[name] = v.astype('float64')
            if ds_param[name].attrs.get('layer_kind') == 'categorical':
                out[name] = np.where(v == NODATA, np.nan, v)
                out[f'{name}_share'] = np.nan
    for name in names:
        if ds_param[name].attrs.get('layer_kind') == 'categorical':
            # class codes as floats: NaN where the most frequent "class" is no data
            out[name] = out[name].where(out[name] != NODATA)
    return out
