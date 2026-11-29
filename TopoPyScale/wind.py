"""
Wind downscaling options: blending with the ERA5 10 m wind, and the terrain modification of MicroMet or of Helbig et
al. (2017).

TopoSCALE takes the wind of the pressure levels at the elevation of the point: free-atmosphere wind, without the
drag of the surface. Two options change it, alone or together (config toposcale.wind_downscaling):

- surface_blend: u = u_pl + w (u10 - u_pl), and the same for v, with u10, v10 the ERA5 10 m wind interpolated to
  the point. w is a constant in [0, 1], or 'surface_effect': the terrain weight of the surface-effect correction of
  temperature (toposcale.surface_effect, REDCAPP or DReaMIT), clipped to [0, 1]: points coupled to the ERA5 surface
  (valleys) get its wind, exposed points (ridges) keep the free-atmosphere wind. This reuse of the temperature
  weight is a TopoPyScale assumption, not a published method.
- terrain: liston_elder, the wind weighting and diverting factors of MicroMet (Liston and Elder, 2006, J.
  Hydrometeorol. 7, 217-234), applied after the blending:

      Ws = W (1 + gs Os + gc Oc),       direction + Od,     Od = -0.5 Os sin(2 (xi - theta))

  with theta the direction the wind blows from, xi the azimuth the slope faces (both clockwise from north),
  Os = beta cos(theta - xi) the slope in the direction of the wind (beta: slope), and Oc the curvature of the terrain
  over the length scale eta, both scaled to [-0.5, 0.5] over the DEM: Os by twice the steepest slope of the DEM, Oc
  by twice its largest absolute curvature. gs = 0.58, gc = 0.42 and eta = 500 m are the values of MicroMet and
  SnowModel.
- terrain: helbig, the downscaling of Helbig et al. (2017, J. Geophys. Res. Atmos. 122, 651-667,
  doi:10.1002/2016JD025593, eqs. 5-6), fitted on ARPS wind fields over 7232 Gaussian random topographies (neutral
  stratification). It scales the speed of the ERA5 10 m wind in the blend, not its direction:

      u = u_pl + w (X u10 - u_pl), and the same for v

  X redistributes a near-surface wind of the coarse grid over the resolved terrain, from the Laplacian of the
  elevations lap = (sum of the 4 neighbours - 4 z) / (4 h) and the mean square slope mu = sqrt((dz/dx^2 + dz/dy^2)
  / 2) of the cell, both over h = 30 m, the cell size of the fit (the nearest multiple of the DEM cell): ridges
  (lap < 0) faster, hollows slower, steep slopes slower. A cluster takes the mean of X over its cells. The
  pressure-level wind is left as it is: taken at the elevation of the point, it is already the wind of exposed
  terrain, and X would count the exposure twice (at Weissfluhjoch, January 2020, X = 1.5 brings its mean of 5.6 m s-1
  to 8.5, against 5.2 measured). The subgrid factor of the paper (eqs. 3-4, the drag of the terrain unresolved by
  the coarse model) is not applied: the ERA5 10 m wind already has the drag of the unresolved orography of the IFS
  (turbulent orographic form drag, since cycle 31r1). helbig needs the blend: surface_blend 1 is the method of the
  paper; surface_effect keeps the free-atmosphere wind on exposed points.

Config:
    toposcale:
      wind_downscaling:
        surface_blend: 0            # weight of the ERA5 10 m wind: 0 (off), a value in [0, 1], or surface_effect
        terrain: none               # none, liston_elder or helbig
        slope_weight: 0.58          # gs
        curvature_weight: 0.42      # gc
        curvature_length: 500       # eta [m]
"""
import numpy as np
import pandas as pd
import logging

logger = logging.getLogger(__name__)

TERRAIN_METHODS = ('none', 'liston_elder', 'helbig')
# options of downscale_block(wind=...) given per point, sliced with the point blocks
POINT_KEYS = ('blend', 'curvature', 'fine')
# Helbig et al. (2017): cell size of the fit [m], and the constants of eq. 6
HELBIG_DX = 30.
HELBIG_FINE = (17.0393, 0.737, 1.0234, 0.3794, 1.9821)
# the terrain factors read the DEM by blocks of rows of about this many cells (plus the rows around them that the
# kernels need): memory of a few tens of MB whatever the size of the DEM
BLOCK_CELLS = 1_000_000
DEFAULTS = {'surface_blend': 0., 'terrain': 'none', 'slope_weight': 0.58, 'curvature_weight': 0.42,
            'curvature_length': 500.}
# ERA5 10 m wind, fetched with the surface fields when surface_blend is on
U10, V10 = '10m_u_component_of_wind', '10m_v_component_of_wind'


def config(cfg):
    """Options of toposcale.wind_downscaling with their defaults; checks the values."""
    cfg = {**DEFAULTS, **{k: v for k, v in dict(cfg or {}).items() if v is not None}}
    unknown = sorted(set(cfg) - set(DEFAULTS))
    if unknown:
        raise ValueError(f'Unknown wind_downscaling options {unknown}: use {sorted(DEFAULTS)}')
    blend = cfg['surface_blend']
    if isinstance(blend, str):
        if blend.lower() not in ('surface_effect', 'none', 'off'):
            raise ValueError(f"wind_downscaling.surface_blend {blend} not supported: a weight in [0, 1] or "
                             f"surface_effect")
        cfg['surface_blend'] = 0. if blend.lower() in ('none', 'off') else 'surface_effect'
    elif not 0 <= float(blend) <= 1:
        raise ValueError(f'wind_downscaling.surface_blend {blend} must be in [0, 1]')
    else:
        cfg['surface_blend'] = float(blend)
    cfg['terrain'] = str(cfg['terrain'] or 'none').lower()
    if cfg['terrain'] not in TERRAIN_METHODS:
        raise ValueError(f'wind_downscaling.terrain {cfg["terrain"]} not supported, use {" or ".join(TERRAIN_METHODS)}')
    if cfg['terrain'] == 'helbig' and cfg['surface_blend'] == 0:
        raise ValueError('wind_downscaling.terrain: helbig downscales the ERA5 10 m wind of the blend: set '
                         'surface_blend to 1 (the method of Helbig et al. 2017), or to surface_effect to keep the '
                         'free-atmosphere wind on exposed points')
    return cfg


def needs_surface_wind(cfg):
    blend = config(cfg)['surface_blend']
    return blend == 'surface_effect' or blend > 0


def curvature(z, dx, eta):
    """
    Terrain curvature of MicroMet on a grid: the mean over the four directions (S-N, W-E, SW-NE, NW-SE) of the
    elevation of the cell minus the mean of its two neighbours at distance eta, divided by 2 eta (2 sqrt(2) eta on
    the diagonals). Neighbours beyond the edge take the value of the edge. For a whole grid in memory; setup() reads
    the DEM by blocks (same values).

    Args:
        z (array): elevation [m], (y, x), NaN for no data
        dx (float): cell size [m]
        eta (float): length scale [m], about half the wavelength of the topographic features

    Returns:
        array: curvature [m-1 times m / m], (y, x)
    """
    n = max(1, int(round(eta / abs(dx))))
    valid = np.isfinite(z)
    p = np.pad(np.where(valid, z, np.nanmean(z)), n, mode='edge')
    return np.where(valid, _curvature_kernel(p, n, n * abs(dx)), np.nan)


def _curvature_kernel(p, n, d):
    """Curvature of the cells of p within n cells of its edges (p: elevation padded by n cells, d = n dx)."""
    ny, nx = p.shape[0] - 2 * n, p.shape[1] - 2 * n
    zf = p[n:n + ny, n:n + nx]

    def at(dy, dxc):
        return p[n + dy:n + dy + ny, n + dxc:n + dxc + nx]

    return ((zf - 0.5 * (at(-n, 0) + at(n, 0))) / (2 * d)
            + (zf - 0.5 * (at(0, -n) + at(0, n))) / (2 * d)
            + (zf - 0.5 * (at(n, -n) + at(-n, n))) / (2 * np.sqrt(2) * d)
            + (zf - 0.5 * (at(-n, -n) + at(n, n))) / (2 * np.sqrt(2) * d)) / 4


def helbig_terrain(z, dx, spacing=HELBIG_DX):
    """
    Terrain parameters of Helbig et al. (2017, eqs. 2 and 5) on a grid, over the cell size of the fit: the
    dimensionless Laplacian lap = (z(x-h) + z(x+h) + z(y-h) + z(y+h) - 4 z) / (4 h) and the squared gradient
    g2 = dz/dx^2 + dz/dy^2 (centred differences), with h the multiple of the DEM cell nearest to spacing. Neighbours
    beyond the edge take the value of the edge.

    Args:
        z (array): elevation [m], (y, x), NaN for no data
        dx (float): cell size [m]
        spacing (float): cell size of the fit [m] (30 m)

    Returns:
        lap, g2 (arrays (y, x), NaN where z is), h [m]
    """
    k = helbig_step(dx, spacing)
    valid = np.isfinite(z)
    p = np.pad(np.where(valid, z, np.nanmean(z)), k, mode='edge')
    lap, g2 = _helbig_kernel(p, k, k * abs(dx))
    return np.where(valid, lap, np.nan), np.where(valid, g2, np.nan), k * abs(dx)


def helbig_step(dx, spacing=HELBIG_DX):
    """Number of DEM cells nearest to the cell size of the fit."""
    return max(1, int(round(spacing / abs(dx))))


def _helbig_kernel(p, k, h):
    """Laplacian and squared gradient of the cells of p within k cells of its edges (p padded by k cells, h = k dx)."""
    ny, nx = p.shape[0] - 2 * k, p.shape[1] - 2 * k
    zf = p[k:k + ny, k:k + nx]
    north, south = p[:ny, k:k + nx], p[2 * k:2 * k + ny, k:k + nx]
    west, east = p[k:k + ny, :nx], p[k:k + ny, 2 * k:2 * k + nx]
    lap = (north + south + west + east - 4 * zf) / (4 * h)
    g2 = ((east - west) / (2 * h)) ** 2 + ((north - south) / (2 * h)) ** 2
    return lap, g2


def helbig_fine(lap, mu):
    """
    Downscaling factor of Helbig et al. (2017, eq. 6), X = (1 - a lap / (1 + a |lap|^b)) c / (1 + d mu^e), floored
    at 0 (reached for lap above about 1, far beyond the fit, |lap| < 0.3).

    Args:
        lap: Laplacian of the elevations (helbig_terrain), positive in hollows
        mu: mean square slope of the cell, sqrt(g2 / 2)
    """
    a, b, c, d, e = HELBIG_FINE
    lap, mu = np.asarray(lap, dtype=float), np.asarray(mu, dtype=float)
    return np.maximum((1 - a * lap / (1 + a * np.abs(lap) ** b)) * c / (1 + d * mu ** e), 0.)


def _row_blocks(ny, nx, halo, block_cells=None):
    """Blocks of rows (r0, r1) of about block_cells cells, with the halo rows around them."""
    block_cells = block_cells or BLOCK_CELLS
    rows = max(block_cells // (nx + 2 * halo) - 2 * halo, 16)
    return [(r0, min(r0 + rows, ny)) for r0 in range(0, ny, rows)]


def _blockwise_nan(da, fun):
    """Reduction of the finite values of a 2D DataArray, read by blocks of rows: fun 'sum_count' or 'max'."""
    da = da.transpose('y', 'x')
    total, count = 0., 0
    for r0, r1 in _row_blocks(*da.shape, 0):
        b = np.asarray(da.isel(y=slice(r0, r1)).values, dtype=float)
        b = b[np.isfinite(b)]
        if fun == 'max':
            total = max(total, float(b.max())) if b.size else total
        else:
            total, count = total + float(b.sum()), count + b.size
    return total if fun == 'max' else total / max(count, 1)


def nearest_index(coords, values):
    """Index of the coordinate nearest to each value (coords sorted, ascending or descending)."""
    coords, values = np.asarray(coords, dtype=float), np.asarray(values, dtype=float)
    desc = coords.size > 1 and coords[0] > coords[-1]
    c = coords[::-1] if desc else coords
    if c.size == 1:
        return np.zeros(values.shape, dtype=int)
    i = np.clip(np.searchsorted(c, values), 1, c.size - 1)
    # halfway between two cells: the first in the order of coords, as argmin
    lower = (values - c[i - 1]) < (c[i] - values) if desc else (values - c[i - 1]) <= (c[i] - values)
    i = i - lower
    return c.size - 1 - i if desc else i


def _matcher(keys, values):
    """Row of keys holding each of values, -1 for values not in keys (keys unique)."""
    order = np.argsort(keys, kind='stable')
    ordered = keys[order]
    pos = np.clip(np.searchsorted(ordered, values), 0, len(keys) - 1)
    return np.where(ordered[pos] == values, order[pos], -1)


def _cluster_codes(ds_param, df):
    """
    Function rows -> the row of df of the cells of these rows of the DEM (flattened), -1 for cells of no point.
    The cells are matched by their integer index (ds_param.point_ind and df.point_ind, as Topoclass writes them),
    which is about 10 times quicker than by their names; by point_name when there is no such index, or when it does
    not give the same rows as the names on rows spread over the DEM.
    """
    names = np.asarray(df.point_name.astype(str).to_numpy(), dtype=str)
    labels = ds_param.point_name.transpose('y', 'x')

    def by_name(rows):
        return _matcher(names, np.asarray(labels.isel(y=rows).values).astype(str).ravel())

    if 'point_ind' not in ds_param or 'point_ind' not in df:
        return by_name
    ind = pd.to_numeric(df.point_ind, errors='coerce').to_numpy(dtype=float)
    if not np.isfinite(ind).all() or len(np.unique(ind)) != len(ind):
        return by_name
    ind = ind.astype(np.int64)
    cells = ds_param.point_ind.transpose('y', 'x')
    # indices 0..n-1 (Topoclass): a lookup table
    table = None
    if ind.min() >= 0 and ind.max() < 4 * len(ind) + 1024:
        table = np.full(ind.max() + 1, -1, dtype=np.int64)
        table[ind] = np.arange(len(ind))

    def by_index(rows):
        lab = np.asarray(cells.isel(y=rows).values).ravel()
        if lab.dtype.kind == 'f':
            lab = np.where(np.isfinite(lab), lab, -1)
        lab = lab.astype(np.int64)
        if table is None:
            return _matcher(ind, lab)
        inside = (lab >= 0) & (lab < table.size)
        return np.where(inside, table[np.where(inside, lab, 0)], -1)

    check = np.unique(np.linspace(0, cells.sizes['y'] - 1, 16).astype(int))
    return by_index if np.array_equal(by_index(check), by_name(check)) else by_name


def terrain_at_points(ds_param, df, per_cluster, halo, kernel, block_cells=None):
    """
    Terrain parameters of the DEM at the points, reading the DEM by blocks of rows: the mean over the cells of each
    cluster (per_cluster, labels ds_param.point_name), or the value of the cell nearest to each point.

    Args:
        ds_param (dataset): DEM parameters (elevation (y, x), point_name for clusters)
        df (dataframe): points (point_name, x, y)
        halo (int): cells around each cell that the kernel reads
        kernel (callable): kernel(p) -> dict of arrays (rows, nx), p the elevation of the rows of a block padded by
            halo cells (no-data cells filled with the mean elevation, the edges of the DEM repeated)
        block_cells (int): cells of a block (default BLOCK_CELLS)

    Returns:
        dict of arrays (point,), and dict of the largest absolute value of each parameter over the DEM
    """
    z = ds_param.elevation.transpose('y', 'x')
    ny, nx = z.shape
    fill = _blockwise_nan(z, 'mean')
    clusters = per_cluster and 'point_name' in ds_param
    if clusters:
        codes = _cluster_codes(ds_param, df)
        sums, counts = {}, {}
    else:
        iy, ix = nearest_index(ds_param.y.values, df.y.values), nearest_index(ds_param.x.values, df.x.values)
        at = {}
    largest = {}
    for r0, r1 in _row_blocks(ny, nx, halo, block_cells):
        a0, a1 = max(r0 - halo, 0), min(r1 + halo, ny)
        b = np.asarray(z.isel(y=slice(a0, a1)).values, dtype=float)
        valid = np.isfinite(b[r0 - a0:r1 - a0])
        p = np.pad(np.where(np.isfinite(b), b, fill), ((halo - (r0 - a0), halo - (a1 - r1)), (halo, halo)),
                   mode='edge')
        del b
        out = {k: np.where(valid, v, np.nan) for k, v in kernel(p).items()}
        del p
        if clusters:
            code = codes(slice(r0, r1))
            known = code >= 0
        for k, v in out.items():
            if valid.any():
                largest[k] = max(largest.get(k, 0.), float(np.nanmax(np.abs(v))))
            if clusters:
                v = v.ravel()
                w = known & np.isfinite(v)
                sums[k] = sums.get(k, 0.) + np.bincount(code[w], weights=v[w], minlength=len(df))
                counts[k] = counts.get(k, 0) + np.bincount(code[w], minlength=len(df))
            else:
                inside = (iy >= r0) & (iy < r1)
                at.setdefault(k, np.full(len(df), np.nan))[inside] = v[iy[inside] - r0, ix[inside]]
    if clusters:
        with np.errstate(invalid='ignore', divide='ignore'):
            return {k: sums[k] / counts[k] for k in sums}, largest
    return at, largest


def setup(df, cfg, ds_param, per_cluster, surface=None):
    """
    Terrain parameters of the points for the wind options, and the argument wind of toposcale_core.downscale_block.

    Args:
        df (dataframe): df_centroids (point_name, x, y, slope, aspect); columns added in place: wind_curvature for
            liston_elder, wind_fine (X), wind_laplacian and wind_mu for helbig
        cfg (dict): config toposcale.wind_downscaling
        ds_param (dataset): DEM parameters (elevation, slope on the DEM grid, and point_name for clusters)
        per_cluster (bool): terrain factor of a point = mean over the cells of its cluster (toposub), else the cell
            of the point
        surface (dict): the surface-effect setup (surface_effect.setup), for surface_blend: surface_effect

    Returns:
        dict for downscale_block(wind=...), or None when both options are off
    """
    cfg = config(cfg)
    blend, terrain = cfg['surface_blend'], cfg['terrain']
    if not (blend == 'surface_effect' or blend > 0) and terrain == 'none':
        return None
    out = {'terrain': terrain}
    if blend == 'surface_effect':
        if surface is None or surface.get('weight') is None:
            raise ValueError('wind_downscaling.surface_blend: surface_effect needs toposcale.surface_effect with '
                             'method redcapp or dreamit')
        out['blend'] = np.clip(np.asarray(surface['weight'], dtype=float), 0., 1.)
    elif blend > 0:
        out['blend'] = np.full(len(df), float(blend))
    if terrain == 'liston_elder':
        if ds_param is None or 'elevation' not in ds_param or 'slope' not in ds_param:
            raise ValueError('wind_downscaling.terrain: liston_elder needs the DEM parameters (compute_dem_param)')
        dx = float(np.abs(np.median(np.diff(ds_param.x.values))))
        n = max(1, int(round(float(cfg['curvature_length']) / dx)))
        values, largest = terrain_at_points(ds_param, df, per_cluster, n,
                                            lambda p: {'c': _curvature_kernel(p, n, n * dx)})
        # scaled to [-0.5, 0.5] by twice the largest absolute curvature of the DEM (a cluster: mean of its cells)
        c_scale = 2 * largest.get('c', 0.)
        slope_scale = 2 * _blockwise_nan(ds_param.slope, 'max')
        oc = values['c'] / c_scale if c_scale > 0 else np.zeros(len(df))
        if not np.isfinite(oc).all():
            raise ValueError('wind_downscaling: no DEM curvature at some points')
        df['wind_curvature'] = oc
        out.update(curvature=oc.astype(float), slope_scale=slope_scale, slope_weight=float(cfg['slope_weight']),
                   curvature_weight=float(cfg['curvature_weight']))
        logger.info(f'---> Wind: MicroMet terrain factors, scaled curvature from {oc.min():.2f} to {oc.max():.2f} '
                    f'(eta {cfg["curvature_length"]:g} m), steepest slope of the DEM '
                    f'{np.rad2deg(slope_scale / 2):.0f} deg')
    if terrain == 'helbig':
        out.update(_setup_helbig(df, ds_param, per_cluster))
    if 'blend' in out:
        logger.info(f'---> Wind: blended with the ERA5 10 m wind, weight from {out["blend"].min():.2f} to '
                    f'{out["blend"].max():.2f}')
    return out


def _setup_helbig(df, ds_param, per_cluster):
    """Downscaling factor X of Helbig et al. (2017) at the points, 'fine' (point,)."""
    if ds_param is None or 'elevation' not in ds_param:
        raise ValueError('wind_downscaling.terrain: helbig needs the DEM parameters (compute_dem_param)')
    dx = float(np.abs(np.median(np.diff(ds_param.x.values))))
    k = helbig_step(dx)
    h = k * dx
    if h > 1.5 * HELBIG_DX:
        logger.warning(f'wind_downscaling.terrain: helbig was fitted on {HELBIG_DX:g} m cells: the Laplacian and the '
                       f'slopes of the {dx:g} m cells of the DEM are smoother, and the terrain factors weaker')

    def kernel(p):
        lap, g2 = _helbig_kernel(p, k, h)
        mu = np.sqrt(g2 / 2)
        return {'fine': helbig_fine(lap, mu), 'lap': lap, 'mu': mu}

    values, _ = terrain_at_points(ds_param, df, per_cluster, k, kernel)
    fine = values['fine']
    if not np.isfinite(fine).all():
        raise ValueError('wind_downscaling: no DEM elevation at some points')
    df['wind_laplacian'], df['wind_mu'], df['wind_fine'] = values['lap'], values['mu'], fine
    logger.info(f'---> Wind: downscaling factor of Helbig et al. (2017) on the 10 m wind, {fine.min():.2f} to '
                f'{fine.max():.2f} (Laplacian over {h:g} m)')
    return {'fine': fine.astype(float), 'spacing': float(h)}
