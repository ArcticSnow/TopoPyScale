"""
Report of a project in one HTML file (mp.report(), topopyscale report): outputs/report.html.

The file holds its data and code: it opens in a browser without a server or a network, so it can be copied from a
cluster to a laptop. It shows what exists when it is written, from any step on:

- the project: period, sampling, points, ERA5 store, the TopoPyScale that made the outputs;
- a map of the DEM (hillshade) with the clusters or points, coloured by a terrain parameter or the period mean (sum
  for precipitation) of a downscaled variable, and the ERA5 grid nodes;
- for the point clicked: its terrain and its series (daily, weekly or monthly means), against the domain mean
  (clusters weighted by their area);
- a table of the points, the state of the outputs (mp.status()), the physics checks, the exports and the
  configuration (outputs/reproduce.yml).

Its size is bounded: the map is reduced to MAP_PIXELS on its longest side, and the series of at most max_values
values (2.5 million, about 7 MB) are embedded, quantized on 16 bits. With more points than fit, a subset spread over
the elevations is embedded (and the points asked for); the others are on the map and in the table.

S. Filhol, J. Fiddes and contributors
"""
import base64
import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

import logging
logger = logging.getLogger(__name__)

FILE = 'report.html'
TEMPLATE = Path(__file__).with_name('report_template.html')
MAP_PIXELS = 700            # longest side of the map, in cells of the reduced DEM
MAX_VALUES = 2_500_000      # values of series embedded: points x time steps x variables
EXPORT_RECORDS = 'exports.json'   # written by Topoclass.export()

# downscaled variables shown: name, label, unit, (scale, offset) from the store's units, period mean or sum
VARIABLES = [
    ('t', 'Air temperature', '°C', (1., -273.15), 'mean'),
    ('tp', 'Precipitation', 'mm', (1., 0.), 'sum'),
    ('snowfall', 'Snowfall', 'mm', (1., 0.), 'sum'),
    ('rainfall', 'Rainfall', 'mm', (1., 0.), 'sum'),
    ('SW', 'Shortwave radiation, downward', 'W/m²', (1., 0.), 'mean'),
    ('LW', 'Longwave radiation, downward', 'W/m²', (1., 0.), 'mean'),
    ('ws', 'Wind speed', 'm/s', (1., 0.), 'mean'),
    ('q', 'Specific humidity', 'g/kg', (1000., 0.), 'mean'),
    ('p', 'Air pressure', 'hPa', (0.01, 0.), 'mean'),
]


def _b64(a):
    return base64.b64encode(np.ascontiguousarray(a).astype(a.dtype.newbyteorder('<')).tobytes()).decode('ascii')


def _quantized(a):
    """Float array as int16 (NaN: -32768) with the scale and offset giving it back, base64."""
    a = np.asarray(a, dtype='float64')
    ok = np.isfinite(a)
    lo, hi = (a[ok].min(), a[ok].max()) if ok.any() else (0., 0.)
    scale = (hi - lo) / 64000 if hi > lo else 1.
    q = np.full(a.shape, -32768, dtype='int16')
    q[ok] = np.round((a[ok] - lo) / scale - 32000).astype('int16')
    return {'scale': scale, 'offset': lo + 32000 * scale, 'data': _b64(q)}


def _list(a, digits=4):
    """Values for JSON: rounded, NaN as null."""
    return [None if not np.isfinite(v) else round(float(v), digits) for v in np.asarray(a, dtype='float64')]


def aggregation(start, end):
    """Time step of the series: daily up to 3 years, weekly up to 20, monthly beyond."""
    days = (pd.Timestamp(end) - pd.Timestamp(start)).days + 1
    if days <= 1100:
        return '1D', 'day'
    if days <= 7300:
        return '7D', 'week'
    return 'MS', 'month'


def hillshade(z, dx, dy, azimuth=315., altitude=45.):
    """Hillshade (0..255) of a north-up grid of elevations with cells dx by dy metres."""
    gy, gx = np.gradient(np.where(np.isfinite(z), z, np.nanmean(z)), dy, dx)
    slope = np.arctan(np.hypot(gx, gy))
    aspect = np.arctan2(-gx, gy)
    az, alt = np.deg2rad(azimuth), np.deg2rad(altitude)
    shade = np.sin(alt) * np.cos(slope) + np.cos(alt) * np.sin(slope) * np.cos(az - np.pi / 2 - aspect)
    return np.clip(255 * shade, 0, 255).astype('uint8')


def _status(mp):
    try:
        st = mp.status()
    except Exception as e:
        logger.warning(f'report: status not available ({type(e).__name__}: {e})')
        return []
    return [{'step': step, 'file': r['file'], 'state': r['state'], 'changes': r['changes'], 'made_with': r['made with']}
            for step, r in st.iterrows()]


def _points(mp, ds_down):
    """Points of the project: from the downscaled store, else the sampling output."""
    if ds_down is not None:
        c = ds_down.coords
        df = pd.DataFrame({k: np.asarray(c[k].values) for k in ['x', 'y', 'elevation', 'slope', 'aspect', 'svf',
                                                                'point_ind'] if k in c},
                          index=pd.Index([str(p) for p in ds_down.point_name.values], name='point_name'))
    elif mp._output_path('sampling').is_file():
        df = mp.points.copy()
        df = df.set_index(df.point_name.astype(str)) if 'point_name' in df else df
    else:
        return None
    from TopoPyScale import topo_param as tp
    out = pd.DataFrame(index=df.index)
    out['x'], out['y'] = df['x'].astype(float), df['y'].astype(float)
    out['elevation'] = df['elevation'].astype(float) if 'elevation' in df else np.nan
    out['slope'] = np.rad2deg(df['slope'].astype(float)) if 'slope' in df else np.nan
    out['aspect'] = tp.aspect_from_north(df['aspect'].astype(float)) if 'aspect' in df else np.nan
    out['svf'] = df['svf'].astype(float) if 'svf' in df else np.nan
    out['point_ind'] = df['point_ind'].astype(int) if 'point_ind' in df else np.arange(len(df))
    return out


def _map(ds_param, points, max_pixels=MAP_PIXELS):
    """Reduced DEM: hillshade, point of each cell (clusters), extent; area of each point (pixels per cluster)."""
    elev = ds_param['elevation']
    elev = elev.isel(band=0, drop=True) if 'band' in elev.dims else elev
    if elev.y.values[0] < elev.y.values[-1]:
        elev = elev.isel(y=slice(None, None, -1))
    z = np.asarray(elev.values, dtype='float64')
    ny, nx = z.shape
    stride = max(1, int(np.ceil(max(ny, nx) / max_pixels)))
    x, y = elev.x.values, elev.y.values
    dx, dy = abs(float(x[1] - x[0])) if nx > 1 else 1., abs(float(y[1] - y[0])) if ny > 1 else 1.
    zs = z[::stride, ::stride]
    out = {'width': int(zs.shape[1]), 'height': int(zs.shape[0]),
           'extent': [float(x.min() - dx / 2), float(x.max() + dx / 2), float(y.min() - dy / 2),
                      float(y.max() + dy / 2)],
           'cell': [dx * stride, dy * stride],
           'shade': _b64(hillshade(zs, dx * stride, dy * stride)),
           'elevation': _quantized(zs), 'labels': None}
    area = None
    if 'point_ind' in ds_param and points is not None:
        ind = ds_param['point_ind']
        ind = ind.isel(band=0, drop=True) if 'band' in ind.dims else ind
        ind = ind.sel(y=elev.y, x=elev.x)
        lab = np.asarray(ind.values, dtype='float64')
        valid = np.isfinite(lab) & (lab >= 0)
        lab = np.where(valid, lab, -1).astype('int64')
        lut = np.full(max(int(lab.max()), int(points.point_ind.max())) + 2, -1, dtype='int32')
        lut[points.point_ind.values] = np.arange(len(points), dtype='int32')
        idx = lut[lab]
        idx[~valid] = -1
        counts = np.bincount(idx[idx >= 0], minlength=len(points))
        if counts.sum():
            area = 100 * counts / counts.sum()
        out['labels'] = _b64(idx[::stride, ::stride].astype('int32'))
    return out, area


def _era5_nodes(mp, extent, margin=0.25):
    """
    ERA5 grid nodes over the DEM and around it (margin in degrees: the nodes the points are interpolated from), in the
    DEM projection.
    """
    c = mp.config
    try:
        from pyproj import Transformer
        store = c.climate.path / c.climate[c.project.climate].zarr_store
        with xr.open_zarr(str(store)) as ds:
            lat, lon = ds.latitude.values, ds.longitude.values
        x0, x1, y0, y1 = extent
        w, s, e, n = Transformer.from_crs(int(c.dem.epsg), 4326, always_xy=True).transform_bounds(x0, y0, x1, y1)
        lo, la = np.meshgrid(lon, lat)
        lo, la = lo.ravel(), la.ravel()
        m = (lo >= w - margin) & (lo <= e + margin) & (la >= s - margin) & (la <= n + margin)
        x, y = Transformer.from_crs(4326, int(c.dem.epsg), always_xy=True).transform(lo[m], la[m])
        return {'x': _list(x, 1), 'y': _list(y, 1), 'lat': _list(la[m], 3), 'lon': _list(lo[m], 3),
                'store': store.name}
    except Exception as e:
        logger.info(f'     report: no ERA5 grid nodes ({type(e).__name__}: {e})')
        return None


def _view(extent, nodes, pad=0.04, min_share=0.4):
    """
    Extent of the map drawn: the DEM and the ERA5 nodes around it, with a margin; the DEM alone when the nodes would
    leave it less than min_share of the width or height (a domain much smaller than an ERA5 cell).
    """
    x0, x1, y0, y1 = extent
    if nodes and nodes['x']:
        vx0, vx1 = min(x0, min(nodes['x'])), max(x1, max(nodes['x']))
        vy0, vy1 = min(y0, min(nodes['y'])), max(y1, max(nodes['y']))
        if (x1 - x0) / (vx1 - vx0) >= min_share and (y1 - y0) / (vy1 - vy0) >= min_share:
            x0, x1, y0, y1 = vx0, vx1, vy0, vy1
    dx, dy = (x1 - x0) * pad, (y1 - y0) * pad
    return [x0 - dx, x1 + dx, y0 - dy, y1 + dy]


def _bins(times, freq):
    """First time step of each period of the series (daily, weekly or monthly), and the start of the periods."""
    first = pd.Series(np.arange(len(times)), index=times).resample(freq).min().dropna()
    return first.values.astype(int), first.index


def _aggregate(block, starts, how):
    """Means (or sums) of a block (points, time) over the periods starting at starts; NaN where no value."""
    ok = np.isfinite(block)
    total = np.add.reduceat(np.where(ok, block, 0.), starts, axis=1)
    count = np.add.reduceat(ok, starts, axis=1)
    with np.errstate(invalid='ignore', divide='ignore'):
        return np.where(count > 0, total if how == 'sum' else total / count, np.nan), total, count


def _series(mp, ds, points, weights, names=None, max_values=MAX_VALUES, block_values=20_000_000):
    """
    Period statistics of each point, and series of a subset of points with the domain mean (weighted), in one pass
    over the store by blocks of points.
    """
    c = mp.config
    start = pd.Timestamp(c.project.start)
    end = pd.Timestamp(c.project.end) + pd.Timedelta('1D') - pd.Timedelta('1ns')
    ds = ds.sel(time=slice(start, end))
    variables = [v for v in VARIABLES if v[0] in ds.data_vars]
    if not variables or ds.sizes['time'] == 0:
        return [], None
    freq, label = aggregation(start, end)
    times = pd.DatetimeIndex(ds.time.values)
    starts, periods = _bins(times, freq)
    n, nt = len(points), len(starts)
    k = int(max(1, min(n, max_values // max(1, nt * len(variables)))))
    names = [p for p in (names or []) if p in points.index]
    chosen = [points.index.get_loc(p) for p in names]
    if k > len(chosen):
        order = np.argsort(points.elevation.fillna(0).values, kind='stable')
        spread = order[np.unique(np.round(np.linspace(0, n - 1, k)).astype(int))]
        chosen += [int(i) for i in spread if i not in chosen][:k - len(chosen)]
    chosen = np.array(sorted(set(chosen)), dtype=int)
    w = np.asarray(weights, dtype='float64')
    step = max(1, int(block_values // max(1, len(times))))
    out = {'agg': label, 'times': [t.strftime('%Y-%m-%d') for t in periods], 'points': chosen.tolist(), 'vars': []}
    map_stats, totals = [], {}
    for name, lab, unit, (scale, offset), how in variables:
        stat = np.full(n, np.nan)
        wsum, wcount = np.zeros(nt), np.zeros(nt)
        sel = np.full((len(chosen), nt), np.nan)
        for a in range(0, n, step):
            block = ds[name].isel(point_name=slice(a, a + step)).transpose('point_name', 'time').values
            block = block.astype('float64') * scale + offset
            agg, total, count = _aggregate(block, starts, how)
            tot, cnt = total.sum(1), count.sum(1)
            with np.errstate(invalid='ignore', divide='ignore'):
                stat[a:a + step] = np.where(cnt > 0, tot if how == 'sum' else tot / cnt, np.nan)
            ok = np.isfinite(agg)
            wsum += (np.where(ok, agg, 0.) * w[a:a + step, None]).sum(0)
            wcount += (ok * w[a:a + step, None]).sum(0)
            here = (chosen >= a) & (chosen < a + step)
            sel[here] = agg[chosen[here] - a]
        with np.errstate(invalid='ignore', divide='ignore'):
            domain = np.where(wcount > 0, wsum / wcount, np.nan)
        out['vars'].append({'key': name, 'label': lab, 'unit': unit, 'how': how, 'domain': _list(domain, 4),
                            **_quantized(sel)})
        map_stats.append({'key': name, 'label': f'{lab}, {"total" if how == "sum" else "mean"} over the period',
                          'unit': unit, 'values': _list(stat, 3), 'group': 'Downscaled'})
        totals[name] = stat
    if 'snowfall' in totals and 'tp' in totals:
        with np.errstate(invalid='ignore', divide='ignore'):
            share = 100 * totals['snowfall'] / np.where(totals['tp'] > 0, totals['tp'], np.nan)
        map_stats.append({'key': 'snow_share', 'label': 'Snowfall share of precipitation', 'unit': '%',
                          'values': _list(share, 1), 'group': 'Downscaled'})
    return map_stats, out


def _layers(mp, pts):
    """Extra layers (dem.layers) of the points, from the points file, with their kind and class labels."""
    if pts is None or not mp._output_path('sampling').is_file():
        return []
    from TopoPyScale import dem_layers as dl
    df = mp.points
    names = [c for c in df.attrs.get('layers', []) if not c.endswith('_share')]
    if not names:
        return []
    df = df.set_index(df.point_name.astype(str)).reindex(pts.index)
    ds = mp.terrain if mp._output_path('dem_param').is_file() else None
    out = []
    for name in names:
        kind = ds[name].attrs.get('layer_kind') if ds is not None and name in ds else 'continuous'
        item = {'key': name, 'kind': kind, 'values': _list(df[name], 3), 'classes': {}, 'share': None}
        if kind == 'categorical':
            item['classes'] = {str(k): v for k, v in dl.classes(ds, name).items()}
            if f'{name}_share' in df:
                item['share'] = _list(df[f'{name}_share'], 1)
        out.append(item)
    return out


def _checks(path):
    if not path.is_file():
        return None
    df = pd.read_csv(path)
    return {'columns': list(df.columns), 'rows': json.loads(df.to_json(orient='values', double_precision=4))}


def _exports(path):
    if not path.is_file():
        return []
    try:
        records = json.loads(path.read_text())
    except ValueError:
        return []
    return [{'name': k, 'files': len(r.get('files', [])), 'example': (r.get('files') or [''])[0],
             'options': r.get('record', {}).get('settings', {}).get('options', {})} for k, r in records.items()]


def _config_text(mp):
    from TopoPyScale import reproduce as rp
    for path in [mp.config.outputs.path / rp.FILE, Path(mp.config.project.directory) / 'config.yml']:
        if path.is_file():
            return path.name, path.read_text()
    return None, None


def _relative(path, root):
    """path relative to root when inside it (outputs/spatial), else absolute."""
    try:
        return str(Path(path).resolve().relative_to(Path(root).resolve()))
    except ValueError:
        return str(path)


def build(mp, points=None, max_values=MAX_VALUES, max_pixels=MAP_PIXELS):
    """The data of the report of a project (Topoclass), as a dictionary for the template."""
    c = mp.config
    from TopoPyScale import __version__ as version
    ds_down = None
    store = mp._output_path('downscaling')
    if store.exists():
        try:
            ds_down = xr.open_zarr(str(store))
        except Exception as e:
            logger.warning(f'report: {store.name} unreadable ({type(e).__name__}: {e})')
    pts = _points(mp, ds_down)
    data = {
        'generated': datetime.now().strftime('%Y-%m-%d %H:%M'), 'version': version,
        'project': {'name': c.project.name or Path(c.project.directory).name,
                    'description': c.project.description or '', 'directory': str(c.project.directory),
                    'outputs': _relative(c.outputs.path, c.project.directory),
                    'start': str(pd.Timestamp(c.project.start).date()),
                    'end': str(pd.Timestamp(c.project.end).date()), 'method': c.sampling.method,
                    'timestep': c.climate[c.project.climate].timestep if c.project.climate == 'era5' else None,
                    'dem': str(c.dem.file), 'epsg': c.dem.epsg},
        'status': _status(mp), 'checks': _checks(c.outputs.path / 'physics_checks.csv'),
        'exports': _exports(c.outputs.path / EXPORT_RECORDS), 'map': None, 'era5': None, 'points': None,
        'stats': [], 'series': None, 'layers': []}
    data['config_file'], data['config'] = _config_text(mp)
    area = None
    if mp._output_path('dem_param').is_file():
        ds_param = mp.terrain
        data['map'], area = _map(ds_param, pts, max_pixels)
        data['era5'] = _era5_nodes(mp, data['map']['extent'])
        data['map']['view'] = _view(data['map']['extent'], data['era5'])
    if pts is None:
        return data
    weights = area if area is not None else np.ones(len(pts))
    data['points'] = {'name': list(pts.index), 'x': _list(pts.x, 1), 'y': _list(pts.y, 1),
                      'elevation': _list(pts.elevation, 1), 'slope': _list(pts.slope, 1),
                      'aspect': _list(pts.aspect, 0), 'svf': _list(pts.svf, 3),
                      'area': None if area is None else _list(area, 3), 'weighted': area is not None}
    data['stats'] = [{'key': 'elevation', 'label': 'Elevation', 'unit': 'm', 'values': data['points']['elevation'],
                      'group': 'Terrain'},
                     {'key': 'slope', 'label': 'Slope', 'unit': '°', 'values': data['points']['slope'],
                      'group': 'Terrain'}]
    if pts.svf.notna().any():
        data['stats'].append({'key': 'svf', 'label': 'Sky view factor', 'unit': '', 'values': data['points']['svf'],
                              'group': 'Terrain'})
    data['layers'] = _layers(mp, pts)
    for layer in data['layers']:
        label = f'{layer["key"]} (layer{", majority class" if layer["kind"] == "categorical" else ""})'
        data['stats'].append({'key': layer['key'], 'label': label, 'unit': '', 'values': layer['values'],
                              'group': 'Layers', 'kind': layer['kind'], 'classes': layer['classes'],
                              'share': layer['share']})
    if ds_down is not None:
        stats, data['series'] = _series(mp, ds_down, pts, weights, points, max_values)
        data['stats'] += stats
    return data


def render(data):
    """The HTML of the report: the template with the data."""
    payload = json.dumps(data, ensure_ascii=False, separators=(',', ':'), allow_nan=False)
    payload = payload.replace('</', '<\\/').replace('<!--', '<\\!--')
    page = TEMPLATE.read_text(encoding='utf-8')
    title = f'{data["project"]["name"]}: TopoPyScale report'
    for ch, rep in [('&', '&amp;'), ('<', '&lt;'), ('>', '&gt;')]:
        title = title.replace(ch, rep)
    return page.replace('__TITLE__', title).replace('"__DATA__"', payload)


def write(mp, path=None, points=None, max_values=MAX_VALUES, max_pixels=MAP_PIXELS):
    """
    Write the report of a project.

    Args:
        mp (Topoclass): the project
        path (str): file. Default outputs/report.html
        points (list): names of points whose series are embedded whatever their number
        max_values (int): values of series embedded (points x time steps x variables)
        max_pixels (int): longest side of the map

    Returns:
        Path: the report
    """
    path = Path(path) if path else mp.config.outputs.path / FILE
    html = render(build(mp, points=points, max_values=max_values, max_pixels=max_pixels))
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.part')
    tmp.write_text(html, encoding='utf-8')
    tmp.replace(path)
    logger.info(f'---> Report written: {path} ({path.stat().st_size / 1e6:.1f} MB)')
    return path
