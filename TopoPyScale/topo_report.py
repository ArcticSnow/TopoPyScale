"""
Report of a project in one HTML file (mp.report(), topopyscale report): outputs/report.html.

The file holds its data and code: it opens in a browser without a server or a network, so it can be copied from a
cluster to a laptop. It shows what exists when it is written, from any step on:

- the project: period, sampling, points, ERA5 store, the TopoPyScale that made the outputs;
- a map of the DEM (hillshade), coloured by a terrain parameter, an extra layer, or a downscaled variable: its mean
  (total for precipitation) over the period, its value on a date (a slider over the days, weeks or months), or its
  mean at an hour of the day, by month (the diurnal cycle). Clusters colour their cells; the ERA5 grid nodes;
- for the point clicked: its terrain and its series, or its diurnal cycle, against the domain mean (clusters
  weighted by their area); clicking a chart moves the map to that date or hour;
- a table of the points, the state of the outputs (mp.status()), the physics checks, the exports and the
  configuration (outputs/reproduce.yml).

Its size is bounded: the map is reduced to MAP_PIXELS on its longest side; the series of every point are embedded
at the finest step (day, week, month, year) that fits in max_values values (3 million, quantized on 16 bits, about
8 MB), with daily series of a subset of the points when that step is coarser (those asked for, and others spread over
the elevations); the diurnal cycle takes at most a third of max_values.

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
FUZZY_PIXELS = 450          # the same with fuzzy mapping, whose cells carry their nearest clusters
FUZZY_NEIGHBOURS = 4        # nearest clusters of a cell kept in the report (most of the weight)
# values of the maps over time (points x steps x variables); a third of it more for the finer series of some points,
# and a third for the diurnal cycle
MAX_VALUES = 3_000_000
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


def _map(ds_param, points, max_pixels=MAP_PIXELS, memberships=None):
    """
    Reduced DEM: hillshade, point of each cell (clusters), extent; area of each point (pixels per cluster). With fuzzy
    memberships, the nearest clusters of each cell and their weights too, and the area of a point is the sum of its
    weights over the cells.
    """
    if memberships is not None:
        max_pixels = min(max_pixels, FUZZY_PIXELS)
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
        if memberships is not None:
            mi = memberships.member_ind.sel(y=elev.y, x=elev.x).values
            mw = memberships.member_weight.sel(y=elev.y, x=elev.x).values.astype('float64')
            rows = np.where(mi >= 0, lut[np.where(mi >= 0, mi, lut.size - 1)], -1)
            mw = np.where(rows >= 0, mw, 0.)
            share = np.bincount(rows[rows >= 0], weights=mw[rows >= 0], minlength=len(points))
            if share.sum():
                area = 100 * share / share.sum()
            k = min(FUZZY_NEIGHBOURS, mi.shape[-1])
            rows, mw = rows[::stride, ::stride, :k], mw[::stride, ::stride, :k]
            total = mw.sum(-1, keepdims=True)
            q = np.where(total > 0, np.round(255 * mw / np.where(total > 0, total, 1)), 0).astype('uint8')
            itype = 'u2' if len(points) < 65535 else 'i4'
            rows = np.where(rows >= 0, rows, 65535 if itype == 'u2' else -1).astype(itype)
            out['fuzzy'] = {'k': int(k), 'itype': itype, 'ind': _b64(rows), 'weight': _b64(q),
                            'exponent': memberships.attrs.get('exponent')}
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


AGG_STEPS = [('1D', 'day'), ('7D', 'week'), ('MS', 'month'), ('YS', 'year')]


def _choose(points, k, names):
    """k points: those asked for, then others spread over the range of elevations."""
    n = len(points)
    chosen = [points.index.get_loc(p) for p in names]
    if k > len(chosen):
        order = np.argsort(points.elevation.fillna(0).values, kind='stable')
        spread = order[np.unique(np.round(np.linspace(0, n - 1, k)).astype(int))]
        chosen += [int(i) for i in spread if i not in chosen][:k - len(chosen)]
    return np.array(sorted(set(chosen)), dtype=int)


def _codes(times, by_month):
    """Class of each time step for the diurnal cycle: hour of the day (UTC), and month of the year if by_month."""
    hours = np.unique(times.hour)
    months = np.unique(times.month) if by_month else np.array([0])
    code = np.searchsorted(hours, times.hour) + (len(hours) * np.searchsorted(months, times.month) if by_month else 0)
    return code, hours, months


class _Block:
    """Values of one time block (frames, series, diurnal) of one variable, filled block of points by block."""

    def __init__(self, n_rows, n_steps, weights):
        self.values = np.full((n_rows, n_steps), np.nan)
        self.wsum, self.wcount, self.w = np.zeros(n_steps), np.zeros(n_steps), weights

    def domain_add(self, agg, a, b):
        ok = np.isfinite(agg)
        self.wsum += (np.where(ok, agg, 0.) * self.w[a:b, None]).sum(0)
        self.wcount += (ok * self.w[a:b, None]).sum(0)

    def domain(self):
        with np.errstate(invalid='ignore', divide='ignore'):
            return np.where(self.wcount > 0, self.wsum / self.wcount, np.nan)


def _time_data(mp, ds, points, weights, names=None, max_values=MAX_VALUES, block_values=10_000_000):
    """
    What the report shows of the downscaled store, in one pass over it by blocks of points:

    - stats: the mean (total for precipitation) of each point over the period, for the map;
    - frames: the series of every point at the finest step (day, week, month, year) whose values fit in max_values:
      the maps over time, and the series of the points;
    - series: when the frames are coarser than the step of the period (aggregation()), the series of a subset of
      points at that step (max_values / 3 values): those asked for (names), then others spread over the elevations;
    - diurnal: the mean of every point at each hour of the day (UTC), by month of the year if it fits in
      max_values / 3 values.

    Each comes with its domain mean, weighted (clusters by their area). Returns (stats, frames, series, diurnal).
    """
    c = mp.config
    start = pd.Timestamp(c.project.start)
    end = pd.Timestamp(c.project.end) + pd.Timedelta('1D') - pd.Timedelta('1ns')
    ds = ds.sel(time=slice(start, end))
    variables = [v for v in VARIABLES if v[0] in ds.data_vars]
    if not variables or ds.sizes['time'] == 0:
        return [], None, None, None
    times = pd.DatetimeIndex(ds.time.values)
    n, nv = len(points), len(variables)
    names = [p for p in (names or []) if p in points.index]
    fine = aggregation(start, end)
    frames = None
    for freq, label in AGG_STEPS[[f for f, _ in AGG_STEPS].index(fine[0]):]:
        starts, periods = _bins(times, freq)
        if n * len(starts) * nv <= max_values:
            frames = {'freq': freq, 'label': label, 'starts': starts, 'periods': periods}
            break
    detail = None
    if frames is None or frames['freq'] != fine[0]:
        starts, periods = _bins(times, fine[0])
        k = int(min(n, (max_values // 3) // max(1, len(starts) * nv)))
        if k or names:
            detail = {'freq': fine[0], 'label': fine[1], 'starts': starts, 'periods': periods,
                      'chosen': _choose(points, max(k, 1), names)}
    n_hours, n_months = len(np.unique(times.hour)), len(np.unique(times.month))
    diurnal = None
    for by_month in ([True, False] if n_months > 1 else [False]):
        size = n * n_hours * (n_months if by_month else 1) * nv
        if size <= max_values // 3:
            code, hours, months = _codes(times, by_month)
            order = np.argsort(code, kind='stable')
            first = np.flatnonzero(np.r_[True, np.diff(code[order]) != 0])
            diurnal = {'by_month': by_month, 'hours': hours, 'months': months, 'order': order, 'first': first,
                       'present': code[order][first], 'n_codes': len(hours) * len(months)}
            break
    w = np.asarray(weights, dtype='float64')
    step = max(1, int(block_values // max(1, len(times))))
    stats, out_f, out_s, out_d, totals = [], [], [], [], {}
    for name, lab, unit, (scale, offset), how in variables:
        stat = np.full(n, np.nan)
        bf = _Block(n, len(frames['starts']), w) if frames else None
        bs = _Block(len(detail['chosen']), len(detail['starts']), w) if detail else None
        bd = _Block(n, diurnal['n_codes'], w) if diurnal else None
        for a in range(0, n, step):
            b = min(n, a + step)
            block = ds[name].isel(point_name=slice(a, b)).transpose('point_name', 'time').values
            block = block.astype('float64') * scale + offset
            ok = np.isfinite(block)
            tot, cnt = np.where(ok, block, 0.).sum(1), ok.sum(1)
            with np.errstate(invalid='ignore', divide='ignore'):
                stat[a:b] = np.where(cnt > 0, tot if how == 'sum' else tot / cnt, np.nan)
            if bf:
                agg = _aggregate(block, frames['starts'], how)[0]
                bf.values[a:b] = agg
                bf.domain_add(agg, a, b)
            if bs:
                agg = _aggregate(block, detail['starts'], how)[0]
                here = (detail['chosen'] >= a) & (detail['chosen'] < b)
                bs.values[here] = agg[detail['chosen'][here] - a]
                bs.domain_add(agg, a, b)
            if bd:
                agg = np.full((b - a, diurnal['n_codes']), np.nan)
                agg[:, diurnal['present']] = _aggregate(block[:, diurnal['order']], diurnal['first'], 'mean')[0]
                bd.values[a:b] = agg
                bd.domain_add(agg, a, b)
        meta = {'key': name, 'label': lab, 'unit': unit, 'how': how}
        if bf:
            out_f.append({**meta, 'domain': _list(bf.domain(), 4), **_quantized(bf.values)})
        if bs:
            out_s.append({**meta, 'domain': _list(bs.domain(), 4), **_quantized(bs.values)})
        if bd:
            out_d.append({**meta, 'domain': _list(bd.domain(), 4), **_quantized(bd.values)})
        stats.append({'key': name, 'label': f'{lab}, {"total" if how == "sum" else "mean"} over the period',
                      'unit': unit, 'values': _list(stat, 3), 'group': 'Downscaled', 'time': True})
        totals[name] = stat
    if 'snowfall' in totals and 'tp' in totals:
        with np.errstate(invalid='ignore', divide='ignore'):
            share = 100 * totals['snowfall'] / np.where(totals['tp'] > 0, totals['tp'], np.nan)
        stats.append({'key': 'snow_share', 'label': 'Snowfall share of precipitation', 'unit': '%',
                      'values': _list(share, 1), 'group': 'Downscaled'})
    dates = lambda idx: [t.strftime('%Y-%m-%d') for t in idx]   # noqa: E731
    f_out = {'agg': frames['label'], 'times': dates(frames['periods']), 'vars': out_f} if frames else None
    s_out = {'agg': detail['label'], 'times': dates(detail['periods']), 'points': detail['chosen'].tolist(),
             'vars': out_s} if detail else None
    d_out = {'by_month': diurnal['by_month'], 'hours': diurnal['hours'].tolist(),
             'months': diurnal['months'].tolist(), 'step_hours': int(_step_hours(times)), 'vars': out_d} \
        if diurnal else None
    return stats, f_out, s_out, d_out


def _step_hours(times):
    """Time step of the store, in hours."""
    return max(1, int(round(np.median(np.diff(times.values)) / np.timedelta64(1, 'h')))) if len(times) > 1 else 1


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
        'stats': [], 'frames': None, 'series': None, 'diurnal': None, 'layers': []}
    data['config_file'], data['config'] = _config_text(mp)
    area = None
    if mp._output_path('dem_param').is_file():
        ds_param = mp.terrain
        members = None
        if pts is not None and mp._fuzzy() and 'point_ind' in ds_param:
            try:
                members = mp.memberships()
            except Exception as e:
                logger.warning(f'report: no fuzzy memberships ({type(e).__name__}: {e}): crisp map')
        data['map'], area = _map(ds_param, pts, max_pixels, members)
        if members is not None:
            t = mp.config.sampling.toposub
            data['map']['fuzzy'].update(exponent=float(t.fuzzy_exponent or 1.4),
                                        neighbours=int(t.fuzzy_neighbours or 8))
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
        stats, data['frames'], data['series'], data['diurnal'] = _time_data(mp, ds_down, pts, weights, points,
                                                                            max_values)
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
        points (list): names of points whose finer series are embedded when the maps over time are coarser
        max_values (int): values of the maps over time (points x steps x variables), the size of the file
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
