"""
TopoSCALE physics on numpy arrays, for many points at once.

All functions are pure: they take numpy arrays and return numpy arrays, with no I/O. Arrays are time-major:
(time, point) for point fields, (time, level, point) after horizontal interpolation of pressure levels.

Formulas of TopoSCALE (Fiddes and Gruber, 2014), used by topo_scale_zarr.py.
"""
import numpy as np


# Monthly precipitation adjustment coefficients [km-1] (Liston and Elder, 2006, MicroMet)
PRECIP_LAPSE_COEF = np.array([0.35, 0.35, 0.35, 0.3, 0.25, 0.2, 0.2, 0.2, 0.2, 0.25, 0.3, 0.35])
PRECIP_LAPSE_MAX_FACTOR = 5.


def _bracket(coords, value):
    """Indices of the two coordinates bracketing value and the normalized position of value between them."""
    coords = np.asarray(coords, dtype=float)
    order = np.argsort(coords)
    c = coords[order]
    k = int(np.clip(np.searchsorted(c, value) - 1, 0, c.size - 2))
    t = float(np.clip((value - c[k]) / (c[k + 1] - c[k]), 0, 1))
    return order[k], order[k + 1], t


def horizontal_weights(row, lats, lons, Xs, Ys, method='idw'):
    """
    Weights of the ERA5 nodes surrounding a point for the horizontal interpolation.

    Args:
        row: point with attributes x, y (DEM projection) and lat, lon (WGS84)
        lats (array): latitudes of the nodes (1D)
        lons (array): longitudes of the nodes (1D)
        Xs (array): x coordinates of the nodes in the DEM projection (2D, latitude x longitude)
        Ys (array): y coordinates of the nodes in the DEM projection (2D, latitude x longitude)
        method (str): 'idw' (inverse squared distance) or 'linear' (bilinear in latitude/longitude)

    Returns:
        array: 2D weights (latitude x longitude), non-negative and summing to 1
    """
    if method == 'idw':
        dist = np.sqrt((row.x - Xs) ** 2 + (row.y - Ys) ** 2)
        if dist.min() < 1e-6:
            # point on an ERA5 node: inverse distance is singular, the node value is the answer
            weights = (dist == dist.min()).astype(float)
        else:
            weights = 1 / dist ** 2
    elif method == 'linear':
        i0, i1, ti = _bracket(lats, row.lat)
        j0, j1, tj = _bracket(lons, row.lon)
        weights = np.zeros((len(lats), len(lons)))
        weights[i0, j0] += (1 - ti) * (1 - tj)
        weights[i1, j0] += ti * (1 - tj)
        weights[i0, j1] += (1 - ti) * tj
        weights[i1, j1] += ti * tj
    else:
        raise ValueError(f'ERROR: interpolation method {method} not available. Use idw or linear')
    return weights / weights.sum()


def seasonal_month(months, latitude=None):
    """
    Month of the northern-hemisphere season of each time step and point: the month itself north of the equator, the
    month shifted by six south of it (January in the south is July in the north), for the monthly coefficients
    derived in the northern hemisphere.

    Args:
        months (array): month of each time step (1-12), (time,) or (time, point)
        latitude (array): latitude of the points [deg], (point,). None: months unchanged

    Returns:
        array: months (1-12), (time, point) if latitude is given
    """
    months = np.asarray(months)
    if latitude is None:
        return months
    m = months[:, None] if months.ndim == 1 else months
    return np.where(np.asarray(latitude, dtype=float)[None, :] < 0, (m + 5) % 12 + 1, m)


def precip_lapse_factor(elev_diff, months, max_factor=PRECIP_LAPSE_MAX_FACTOR):
    """
    Precipitation elevation adjustment factor (1 + c dz) / (1 - c dz) of Liston and Elder (2006).

    The factor diverges for c dz -> 1 (dz ~ 2.9 km with c = 0.35 km-1) and becomes negative beyond. c dz is therefore
    bounded so that the factor stays within [1/max_factor, max_factor].

    Args:
        elev_diff (array): elevation of the point minus elevation of the ERA5 surface [m]
        months (array): month of each time step (1-12), in the northern-hemisphere season (seasonal_month)
        max_factor (float): upper bound of the factor (> 1)

    Returns:
        array: adjustment factor
    """
    x = PRECIP_LAPSE_COEF[np.asarray(months) - 1] * np.asarray(elev_diff) * 1e-3
    x_max = (max_factor - 1) / (max_factor + 1)
    x = np.clip(x, -x_max, x_max)
    return (1 + x) / (1 - x)


G = 9.81            # gravity [m s-2]
R = 287.05          # gas constant of dry air [J K-1 kg-1]
EPS = 0.622         # ratio of molecular weights water / dry air [-]
SIGMA = 5.67e-8     # Stefan-Boltzmann constant [W m-2 K-4]
LW_X1, LW_X2 = 0.43, 5.7   # clear-sky emissivity coefficients
T_TERRAIN = 273.15  # temperature of the surrounding terrain in the LW terrain term [K], option 'fixed'
MU_MIN = np.cos(np.deg2rad(85.))   # floor of cos(zenith) in the beam ratio of the circumsolar diffuse
DIFFUSE_MODELS = ['isotropic', 'hay_davies']


# ---------------------------------------------------------------------------------------------------------------------
#  horizontal interpolation
# ---------------------------------------------------------------------------------------------------------------------
def neighbours(points, lats, lons, transformer, method='idw'):
    """
    Indices of the 3x3 ERA5 nodes around each point and their interpolation weights.

    Args:
        points (dataframe): with columns x, y (DEM projection), lat, lon, point_name
        lats, lons (array): ERA5 latitude and longitude coordinates (1D)
        transformer (pyproj.Transformer): WGS84 -> DEM projection
        method (str): 'idw' or 'linear', see horizontal_weights()

    Returns:
        ilat (int array, npts x 3), ilon (int array, npts x 3), weights (float array, npts x 3 x 3)
    """
    lats, lons = np.asarray(lats), np.asarray(lons)
    lon2, lat2 = np.meshgrid(lons, lats)
    X, Y = transformer.transform(lon2.ravel(), lat2.ravel())
    X, Y = np.reshape(X, lon2.shape), np.reshape(Y, lon2.shape)
    n = len(points)
    ilat, ilon = np.empty((n, 3), dtype=int), np.empty((n, 3), dtype=int)
    weights = np.empty((n, 3, 3))
    for i, row in enumerate(points.itertuples(index=False)):
        il, jl = int(np.abs(lats - row.lat).argmin()), int(np.abs(lons - row.lon).argmin())
        if not (1 <= il <= lats.size - 2 and 1 <= jl <= lons.size - 2):
            raise ValueError(f'Point {row.point_name} (lat {row.lat:.3f}, lon {row.lon:.3f}) is at the edge of the '
                             'climate data domain: the 3x3 neighbouring nodes are not all available. '
                             'Extend the extent of the climate data.')
        ilat[i] = [il - 1, il, il + 1]
        ilon[i] = [jl - 1, jl, jl + 1]
        weights[i] = horizontal_weights(row, lats[ilat[i]], lons[ilon[i]],
                                        X[np.ix_(ilat[i], ilon[i])], Y[np.ix_(ilat[i], ilon[i])], method=method)
    return ilat, ilon, weights


def weight_matrix(ilat, ilon, weights, nlat, nlon):
    """
    Interpolation weights as a matrix (node x point) on a box of nlat x nlon ERA5 nodes.

    Args:
        ilat, ilon (int arrays): npts x 3, indices of the neighbours within the box
        weights (array): npts x 3 x 3
        nlat, nlon (int): size of the box

    Returns:
        array or scipy sparse matrix: (nlat * nlon, npts). Dense for small boxes, sparse otherwise.
    """
    npts = ilat.shape[0]
    rows = (ilat[:, :, None] * nlon + ilon[:, None, :]).reshape(-1)
    cols = np.repeat(np.arange(npts), 9)
    if nlat * nlon * npts <= 5e6:
        W = np.zeros((nlat * nlon, npts))
        np.add.at(W, (rows, cols), weights.reshape(-1))
        return W
    from scipy import sparse
    return sparse.csc_matrix((weights.reshape(-1), (rows, cols)), shape=(nlat * nlon, npts))


def apply_weights(field, W):
    """
    Horizontal interpolation of field (..., nlat, nlon) with a weight matrix from weight_matrix(): (..., npts).
    """
    lead = field.shape[:-2]
    flat = field.reshape(-1, field.shape[-2] * field.shape[-1])
    out = flat @ W if isinstance(W, np.ndarray) else (W.T @ flat.T).T
    return np.asarray(out).reshape(lead + (W.shape[1],))


def interpolate_horizontal(field, ilat, ilon, weights):
    """
    Weighted sum over the 3x3 neighbours of each point.

    Args:
        field (array): (..., nlat, nlon), the last two dimensions indexed by ilat and ilon
        ilat, ilon (int arrays): npts x 3, indices in the last two dimensions of field
        weights (array): npts x 3 x 3

    Returns:
        array: (..., npts)
    """
    return apply_weights(field, weight_matrix(ilat, ilon, weights, field.shape[-2], field.shape[-1]))


# ---------------------------------------------------------------------------------------------------------------------
#  vertical interpolation
# ---------------------------------------------------------------------------------------------------------------------
def interpolate_vertical(plev, elevation, level_hpa):
    """
    Linear interpolation in height between the two pressure levels bracketing each point, and pressure from the
    hypsometric equation. When a point is below the lowest pressure level, the lowest level is used (per time step).

    Args:
        plev (dict): 'z' (geopotential height, m), and any of 't', 'q', 'u', 'v', each (time, level, point).
            Levels sorted by increasing pressure (the last level is the lowest in altitude)
        elevation (array): point elevation [m], (point,)
        level_hpa (array): pressure of the levels [hPa], (level,)

    Returns:
        dict: those of 't', 'q', 'u', 'v' in plev, and 'p' (Pa) with 't', each (time, point)
    """
    z = plev['z']
    nlev = z.shape[1]
    k = (z > elevation[None, None, :]).sum(axis=1)  # number of levels above the point
    if (k == 0).any():
        raise ValueError(f'ERROR: Upper pressure level {np.min(level_hpa)} hPa geopotential is lower than the '
                         f'elevation of some points (max {elevation.max():.0f} m). Download higher pressure levels.')
    top = (k - 1)[:, None, :]
    bot = np.minimum(k, nlev - 1)[:, None, :]

    def take(a, idx):
        return np.take_along_axis(a, idx, axis=1)[:, 0, :]

    z_top, z_bot = take(z, top), take(z, bot)
    d_top, d_bot = np.abs(z_top - elevation), np.abs(z_bot - elevation)
    with np.errstate(invalid='ignore', divide='ignore'):
        w_bot = np.where(k < nlev, d_top / (d_top + d_bot), 0.)
    w_top = 1. - w_bot
    out = {v: take(plev[v], bot) * w_bot + take(plev[v], top) * w_top for v in ['t', 'q', 'u', 'v'] if v in plev}
    if 't' in plev:
        p_top = np.asarray(level_hpa, dtype=float)[top[:, 0, :]] * 100.
        out['p'] = p_top * np.exp(-(elevation - z_top) / (0.5 * (take(plev['t'], top) + out['t']) * R / G))
    return out


# ---------------------------------------------------------------------------------------------------------------------
#  thermodynamics, wind, precipitation
# ---------------------------------------------------------------------------------------------------------------------
def q_from_dewpoint(d2m, sp):
    """Specific humidity [kg kg-1] from dew point [K] and pressure [Pa] (Magnus, as meteo_util.dewT_2_q_magnus)."""
    vpsl = 610.94 * np.exp(17.625 * (d2m - 273.15) / (243.04 + (d2m - 273.15)))
    wsl = EPS * vpsl / (sp - vpsl)
    return wsl / (1 + wsl)


def vapor_pressure_from_q(q, p):
    """Vapour pressure [Pa] from specific humidity and pressure (exact inverse of q_from_dewpoint)."""
    return q * p / (EPS + (1 - EPS) * q)


def dewpoint_from_vp(vp):
    """Dew point [K] from vapour pressure [Pa] (inverse of the Magnus formula of q_from_dewpoint)."""
    lnr = np.log(np.maximum(vp, 1e-3) / 610.94)
    return 273.15 + 243.04 * lnr / (17.625 - lnr)


def surface_signal(plev, surf, level_hpa):
    """
    ERA5 surface effect at the grid surface: 2 m temperature and dew point minus their pressure-level values at the
    elevation of the ERA5 surface (inversions, cold-air pools, diurnal cycle missing from free-atmosphere air).

    Args:
        plev (dict): pressure-level fields as in interpolate_vertical, geopotential height 'z' in m
        surf (dict): 'z_surf' (m2 s-2), 't2m', 'd2m', each (time, point)

    Returns:
        dT, dTd [K], both (time, point)
    """
    grid = interpolate_vertical(plev, surf['z_surf'][0] / G, level_hpa)
    td_grid = dewpoint_from_vp(vapor_pressure_from_q(grid['q'], grid['p']))
    return surf['t2m'] - grid['t'], surf['d2m'] - td_grid


def surface_correction(t, q, p, dT, dTd, weight, beta=0., dewpoint=True):
    """
    Add the terrain-weighted surface effect to pressure-level temperature and humidity (REDCAPP, DReaMIT):
    T = T_pl + w dT + beta and Td = Td_pl + w dTd, with Td capped at T. w = 0 and beta = 0 return t and q.

    Args:
        t, q, p: pressure-level temperature [K], specific humidity [kg kg-1] and pressure [Pa] at the points
        dT, dTd: surface_signal() at the points, (time, point)
        weight (array): surface-coupling weight w, (point,)
        beta (array or float): additive offset [K], (time, 1) or scalar
        dewpoint (bool): correct the humidity too

    Returns:
        corrected t, q
    """
    t_new = t + weight * dT + beta
    if not dewpoint:
        return t_new, q
    td = dewpoint_from_vp(vapor_pressure_from_q(q, p)) + weight * dTd
    return t_new, q_from_dewpoint(np.minimum(td, t_new), p)


def mixing_ratio(q):
    """As meteo_util.mixing_ratio."""
    return 0.5 * (1 - np.sqrt(1 - 4 * q))


def vapor_pressure(p, w):
    """As meteo_util.vapor_pressure [Pa]."""
    return 0.5 * p * (-1 + np.sqrt(1 + 4 * w / EPS))


def wind_speed_direction(u, v):
    """Wind speed [m s-1] and direction the wind blows from, clockwise from north [rad, 0-2pi]."""
    return np.sqrt(u ** 2 + v ** 2), np.mod(np.arctan2(-u, -v), 2 * np.pi)


def wind_components(ws, wd):
    """u, v [m s-1] of a wind of speed ws blowing from the direction wd (clockwise from north, rad)."""
    return -ws * np.sin(wd), -ws * np.cos(wd)


def wind_terrain(u, v, slope, aspect, curvature, slope_scale, slope_weight=0.58, curvature_weight=0.42):
    """
    Wind weighting and diverting factors of MicroMet (Liston and Elder, 2006, eqs. 15-19).

    Args:
        u, v (array): wind [m s-1], (time, point)
        slope, aspect (array): [rad], (point,), aspect 0 = south, positive towards east (TopoPyScale convention)
        curvature (array): terrain curvature scaled to [-0.5, 0.5] over the DEM, (point,)
        slope_scale (float): twice the steepest slope of the DEM [rad], scaling the slope in the wind direction
        slope_weight, curvature_weight (float): gs and gc

    Returns:
        u, v (array): wind after the terrain modification, (time, point)
    """
    ws, wd = wind_speed_direction(u, v)
    xi = np.pi - np.asarray(aspect, dtype=float)    # azimuth the slope faces, clockwise from north
    omega_s = np.asarray(slope, dtype=float) * np.cos(wd - xi) / slope_scale if slope_scale > 0 else 0. * wd
    weight = np.maximum(1 + slope_weight * omega_s + curvature_weight * np.asarray(curvature, dtype=float), 0.)
    wd = wd - 0.5 * omega_s * np.sin(2 * (xi - wd))
    return wind_components(weight * ws, wd)


def precipitation(tp_m, elev_diff, months, tstep_h, lapse_rate_flag, max_factor=PRECIP_LAPSE_MAX_FACTOR,
                  acc_hours=1, latitude=None):
    """
    Args:
        tp_m (array): interpolated ERA5 precipitation [m] accumulated over the acc_hours hours ending at the time stamp,
            (time, point)
        elev_diff (array): point elevation - ERA5 surface elevation [m], (time, point)
        months (array): month of each time step, (time,)
        tstep_h (int): time step in hours. tp_m is scaled by tstep_h / acc_hours: 1 when the accumulation covers the
            time step
        acc_hours (int): hours accumulated in tp_m
        latitude (array): latitude of the points [deg], (point,): the monthly coefficients follow the season of each
            hemisphere. None: northern-hemisphere months
    Returns:
        tp [mm per time step], precip_lapse_rate [-], both (time, point)
    """
    if lapse_rate_flag:
        m = np.broadcast_to(seasonal_month(months, latitude) if latitude is not None else months[:, None],
                            elev_diff.shape)
        factor = precip_lapse_factor(elev_diff, m, max_factor)
    else:
        factor = np.ones_like(tp_m)
    return factor * tp_m * (tstep_h / acc_hours) * 1e3, factor


# ---------------------------------------------------------------------------------------------------------------------
#  radiation
# ---------------------------------------------------------------------------------------------------------------------
CP = 1004.           # specific heat of dry air at constant pressure [J kg-1 K-1]
LV = 2.501e6         # latent heat of vaporisation [J kg-1]
PHASE_METHODS = ('wet_bulb', 'air_temperature')


def wet_bulb_temperature(t, p, q, tol=1e-4, max_iter=20):
    """
    Psychrometric wet-bulb temperature [K]: the Tw solving e_s(Tw) = e + gamma (T - Tw), with e the vapour pressure,
    e_s the saturation vapour pressure (Magnus, as q_from_dewpoint) and gamma = cp p / (eps Lv) the psychrometric
    constant at the pressure p. Newton iterations from T; Tw is at most T.

    Args:
        t (array): air temperature [K]
        p (array): pressure [Pa]
        q (array): specific humidity [kg kg-1]
        tol (float): stop when every step is below tol [K]
        max_iter (int): most iterations

    Returns:
        array: wet-bulb temperature [K]
    """
    t, p = np.asarray(t, dtype=float), np.asarray(p, dtype=float)
    e = vapor_pressure_from_q(np.asarray(q, dtype=float), p)
    gamma = CP * p / (EPS * LV)
    tw = t.copy()
    for _ in range(max_iter):
        c = tw - 273.15
        es = 610.94 * np.exp(17.625 * c / (243.04 + c))
        step = (es - e - gamma * (t - tw)) / (es * 17.625 * 243.04 / (243.04 + c) ** 2 + gamma)
        tw = tw - step
        if np.nanmax(np.abs(step), initial=0.) < tol:
            break
    return np.minimum(tw, t)


def precip_phase(tp, t, p=None, q=None, method='wet_bulb', t_snow=-0.5, t_rain=2.5, t_air_max=4.):
    """
    Split precipitation into snowfall and rainfall on a temperature ramp: all snow below t_snow, all rain above
    t_rain, linear in between. The temperature is the wet-bulb temperature (method wet_bulb, Wang et al. 2019: it is
    close to the temperature of a falling hydrometeor, below the air temperature in dry air), or the air temperature
    (air_temperature). With wet_bulb, all precipitation is rain above the air temperature t_air_max, so that very dry
    and warm air gives no snow.

    Args:
        tp (array): precipitation (any unit, e.g. mm per time step)
        t (array): air temperature [K]
        p, q (array): pressure [Pa] and specific humidity [kg kg-1], for wet_bulb
        method (str): 'wet_bulb' or 'air_temperature'
        t_snow, t_rain (float): ends of the ramp [deg C]
        t_air_max (float): air temperature above which all is rain, wet_bulb only [deg C]

    Returns:
        snowfall, rainfall (arrays, unit of tp, summing to tp)
    """
    if method not in PHASE_METHODS:
        raise ValueError(f'precip_phase method {method!r} is not one of {", ".join(PHASE_METHODS)}')
    if not t_rain > t_snow:
        raise ValueError(f'precip_phase: t_rain ({t_rain}) must be above t_snow ({t_snow})')
    t = np.asarray(t, dtype=float)
    temp = wet_bulb_temperature(t, p, q) if method == 'wet_bulb' else t
    snow_fraction = np.clip((t_rain - (temp - 273.15)) / (t_rain - t_snow), 0., 1.)
    if method == 'wet_bulb':
        snow_fraction = np.where(t - 273.15 > t_air_max, 0., snow_fraction)
    tp = np.asarray(tp, dtype=float)
    snowfall = tp * snow_fraction
    return snowfall, tp - snowfall


def longwave(t, vp, t2m, vp_surf, strd, svf, slope, terrain_flag, acc_seconds=3600., t_terrain=T_TERRAIN):
    """
    Downwelling longwave [W m-2]: clear-sky emissivity at the point plus the cloud emissivity of ERA5.

    Args:
        t, vp: air temperature [K] and vapour pressure [Pa] at the points, (time, point)
        t2m, vp_surf, strd: ERA5 surface temperature [K], vapour pressure [Pa], and strd [J m-2 accumulated over
            acc_seconds], (time, point)
        svf, slope: sky view factor [-] and slope [rad], (point,)
        acc_seconds (float): accumulation period of strd [s]
        t_terrain (float or array): temperature of the surrounding terrain [K], scalar or (time, point), for the
            longwave it emits (emissivity 0.99) when terrain_flag
    """
    cse = 0.23 + LW_X1 * (vp / t) ** (1 / LW_X2)
    cse_grid = 0.23 + LW_X1 * (vp_surf / t2m) ** (1 / LW_X2)
    cle = (strd / acc_seconds) / (SIGMA * t2m ** 4) - cse_grid
    lw = svf * (cse + cle) * SIGMA * t ** 4
    if terrain_flag:
        lw = lw + 0.5 * (1 + np.cos(slope)) * (1 - svf) * 0.99 * SIGMA * np.asarray(t_terrain, dtype=float) ** 4
    return lw, cse


def horizon_at_sun(profiles, horizon_azimuth_deg, sun_azimuth):
    """
    Horizon angle in the direction of the sun (nearest azimuth bin, as xarray .sel(method='nearest')).

    Args:
        profiles (array): horizon angles [rad], (point, azimuth)
        horizon_azimuth_deg (array): azimuth of the bins [deg], sorted ascending
        sun_azimuth (array): solar azimuth [rad], (time, point)
    """
    az = np.asarray(horizon_azimuth_deg, dtype=float)
    s = np.rad2deg(sun_azimuth)
    idx = np.clip(np.searchsorted(az, s), 1, az.size - 1)
    # ties go to the larger azimuth, as pandas get_indexer(method="nearest")
    idx = np.where(np.abs(s - az[idx - 1]) < np.abs(az[idx] - s), idx - 1, idx)
    return profiles[np.arange(s.shape[1])[None, :], idx]


def shortwave(ssrd, sp, p, solar, slope, aspect, svf, shade, acc_seconds=3600., fdir=None,
              diffuse_model='isotropic', albedo=0.):
    """
    Shortwave partition and terrain corrections.

    Args:
        ssrd (array): ERA5 ssrd [J m-2 accumulated over acc_seconds], (time, point)
        sp (array): ERA5 surface pressure [Pa], (time, point)
        p (array): pressure at the point [Pa], (time, point)
        solar (dict): 'mu0', 'SWtoa', 'zenith', 'azimuth' (rad), 'sunset' (bool), each (time, point)
        slope, aspect, svf (array): (point,), angles in rad, aspect 0 = south
        shade (bool array): sun behind the local horizon, (time, point)
        acc_seconds (float): accumulation period of ssrd [s], the window of solar['SWtoa']
        fdir (array): ERA5 direct solar radiation on a horizontal surface [J m-2 accumulated over acc_seconds],
            (time, point). None: the direct/diffuse split of the grid comes from the clearness index (Ruiz-Arias et
            al., 2010)
        diffuse_model (str): 'isotropic': sky diffuse scaled by the sky view factor; 'hay_davies': the circumsolar
            part, a share of the diffuse equal to the anisotropy index (direct / TOA, Hay and Davies 1980), comes
            from the direction of the sun (projected on the slope and shaded as the beam), the rest is isotropic
        albedo (float or array): albedo of the surrounding terrain, scalar or (time, point). The terrain seen by
            the point (1 - svf) reflects the global radiation of a level surface at the point, added to the diffuse.
            0: no terrain reflection

    Returns:
        dict: 'SW', 'SW_direct', 'SW_diffuse' (sky and terrain), 'cos_illumination', 'SW_terrain' (reflected by the
        terrain, part of SW_diffuse), each (time, point)
    """
    mu0, swtoa, day = solar['mu0'], solar['SWtoa'], ~solar['sunset']
    with np.errstate(invalid='ignore', divide='ignore'):
        kt = np.where(day, ssrd / acc_seconds / swtoa, 0.)
        kt = np.clip(kt, 0, 1)
        sw_grid = np.maximum(ssrd / acc_seconds, 0.)
        if fdir is None:
            kd = 0.952 - 1.041 * np.exp(-np.exp(2.3 - 4.702 * kt))
            diffuse_grid = kd * sw_grid
            direct_grid = np.minimum(sw_grid - diffuse_grid, swtoa)
        else:
            # split of the ERA5 radiation scheme, the direct beam kept within [0, SW] and below the TOA irradiance
            direct_grid = np.where(day, np.clip(fdir / acc_seconds, 0., np.minimum(sw_grid, swtoa)), 0.)
            diffuse_grid = sw_grid - direct_grid
        # Beer's law: extinction coefficient of the ERA5 column, applied with the pressure at the point
        ka = np.where(day, G * mu0 / sp * np.log(swtoa / direct_grid), 0.)
        cos_i = mu0 * np.cos(slope) + np.sin(solar['zenith']) * np.sin(slope) * np.cos(solar['azimuth'] - aspect)
        cos_i = np.maximum(cos_i, 0.)
        direct_flat = np.where(day, swtoa * np.exp(-ka * p / (G * mu0)), 0.)
        direct = np.where(day, direct_flat * cos_i / mu0 * (1 - shade), 0.)
        if diffuse_model == 'hay_davies':
            ai = np.where(day, np.clip(direct_grid / swtoa, 0., 1.), 0.)
            rb = np.where(day, cos_i / np.maximum(mu0, MU_MIN), 0.)
            diffuse = diffuse_grid * ((1 - ai) * svf + ai * rb * (1 - shade))
        elif diffuse_model == 'isotropic':
            diffuse = svf * diffuse_grid
        else:
            raise ValueError(f'diffuse_model {diffuse_model} not supported, use {" or ".join(DIFFUSE_MODELS)}')
    terrain = np.asarray(albedo, dtype=float) * (1 - svf) * (direct_flat + diffuse_grid)
    diffuse = diffuse + terrain
    return {'SW': diffuse + direct, 'SW_direct': direct, 'SW_diffuse': diffuse, 'cos_illumination': cos_i,
            'SW_terrain': terrain}


# ---------------------------------------------------------------------------------------------------------------------
#  full chain for one block of time steps and points
# ---------------------------------------------------------------------------------------------------------------------
def downscale_block(plev, surf, level_hpa, months, points, solar, shade, tstep_h, lw_terrain_flag,
                    precip_lapse_rate_flag, precip_lapse_rate_max_factor=PRECIP_LAPSE_MAX_FACTOR, surface=None,
                    acc_hours=1, radiation=None, wind=None, compute=None, phase=None):
    """
    Downscale one block of time steps for a set of points.

    Args:
        plev (dict): horizontally interpolated pressure-level fields 'z' (m2 s-2), 't', 'q', 'u', 'v',
            each (time, level, point)
        surf (dict): horizontally interpolated surface fields 'z_surf' (m2 s-2), 'sp', 't2m', 'd2m', 'tp', 'ssrd',
            'strd', and optionally 'fdir' (direct/diffuse split of ERA5), each (time, point)
        level_hpa (array): pressure levels [hPa]
        months (array): month of each time step
        points (dict): 'elevation', 'slope', 'aspect', 'svf', each (point,), and optionally 'lat' [deg] for the
            season of the precipitation coefficients
        solar (dict): see shortwave(), each (time, point)
        shade (bool array): (time, point)
        tstep_h (int): time step of the data in hours
        surface (dict): optional surface-effect correction (surface_effect.py): 'weight' (point,) or None for the
            diagnostics only, 'beta' (time,) or scalar, 'dewpoint' (bool), 'lw_consistent' (bool, longwave from the
            corrected temperature and humidity). None: no correction, outputs unchanged
        acc_hours (int): hours accumulated in surf 'tp', 'ssrd' and 'strd' (ending at the time stamp)
        radiation (dict): options of the radiation: 'lw_terrain_temperature' ('air': the air temperature at the
            point, 'fixed': 273.15 K, a value [K], or an array (time, point)), 'diffuse_model' ('isotropic' or
            'hay_davies'), 'albedo' (of the surrounding terrain, scalar or (time, point); 0: no reflection).
            Default: fixed terrain temperature, isotropic diffuse, no reflection
        wind (dict): wind options (wind.setup): 'blend' (point,) weight of the ERA5 10 m wind surf['u10'],
            surf['v10']; 'terrain' 'liston_elder' with 'curvature' (point,), 'slope_scale', 'slope_weight',
            'curvature_weight', or 'helbig' with 'fine' (point,), the factor of the 10 m wind in the blend. None:
            pressure-level wind
        compute (set): variables to compute (variables.resolve().compute): plev, surf, points and solar need only
            hold what they take. None: all of them. Each variable is computed by the same equations either way
        phase (dict): split of the precipitation into snowfall and rainfall, the options of precip_phase() ('method',
            't_snow', 't_rain', 't_air_max'). None: no split

    Returns:
        dict of (time, point) arrays: t, q, u, v, p, ws, wd, tp, precip_lapse_rate, w, vp, cse, LW,
        SW, SW_direct, SW_diffuse, cos_illumination; with surface, also t_pl, dT_surf, dTd_surf; with phase, also
        snowfall and rainfall
    """
    def wants(*names):
        return compute is None or not compute.isdisjoint(names)

    elev = points['elevation']
    out = {}
    if 'z' in plev:
        plev = dict(plev, z=plev['z'] / G)
        out = interpolate_vertical(plev, elev, level_hpa)
    t_lw, q_lw = out.get('t'), out.get('q')
    if surface is not None and wants('t', 'q', 't_pl', 'dT_surf', 'dTd_surf'):
        out['t_pl'] = out['t']
        out['dT_surf'], out['dTd_surf'] = surface_signal(plev, surf, level_hpa)
        if surface.get('weight') is not None:
            beta = np.reshape(surface.get('beta', 0.), (-1, 1))
            out['t'], out['q'] = surface_correction(out['t'], out['q'], out['p'], out['dT_surf'], out['dTd_surf'],
                                                    surface['weight'], beta, surface.get('dewpoint', True))
            if surface.get('lw_consistent', True):
                t_lw, q_lw = out['t'], out['q']
    if wind is not None and wants('u', 'v', 'ws', 'wd'):
        if wind.get('blend') is not None:
            w = np.asarray(wind['blend'], dtype=float)[None, :]
            # helbig: the 10 m wind downscaled to the terrain of the point (the pressure-level wind is already exposed)
            x = np.asarray(wind['fine'], dtype=float)[None, :] if wind.get('terrain') == 'helbig' else 1.
            out['u'] = out['u'] + w * (x * surf['u10'] - out['u'])
            out['v'] = out['v'] + w * (x * surf['v10'] - out['v'])
        if wind.get('terrain') == 'liston_elder':
            out['u'], out['v'] = wind_terrain(out['u'], out['v'], points['slope'], points['aspect'],
                                              wind['curvature'], wind['slope_scale'], wind['slope_weight'],
                                              wind['curvature_weight'])
    if wants('ws', 'wd'):
        out['ws'], out['wd'] = wind_speed_direction(out['u'], out['v'])
    if wants('tp', 'precip_lapse_rate'):
        out['tp'], out['precip_lapse_rate'] = precipitation(surf['tp'], elev[None, :] - surf['z_surf'] / G, months,
                                                            tstep_h, precip_lapse_rate_flag,
                                                            precip_lapse_rate_max_factor, acc_hours, points.get('lat'))
    if phase is not None and wants('snowfall', 'rainfall'):
        out['snowfall'], out['rainfall'] = precip_phase(out['tp'], out['t'], out.get('p'), out.get('q'), **phase)
    if wants('w', 'vp', 'LW', 'cse'):
        out['w'] = mixing_ratio(out['q'])
    if wants('vp', 'LW', 'cse'):
        out['vp'] = vapor_pressure(out['p'], out['w'])
    acc_seconds = 3600. * acc_hours
    radiation = radiation or {}
    if wants('LW', 'cse'):
        vp_surf = vapor_pressure(surf['sp'], mixing_ratio(q_from_dewpoint(surf['d2m'], surf['sp'])))
        vp_lw = out['vp'] if q_lw is out['q'] else vapor_pressure(out['p'], mixing_ratio(q_lw))
        t_terrain = radiation.get('lw_terrain_temperature', 'fixed')
        if isinstance(t_terrain, str):
            t_terrain = {'air': t_lw, 'fixed': T_TERRAIN}[t_terrain]
        out['LW'], out['cse'] = longwave(t_lw, vp_lw, surf['t2m'], vp_surf, surf['strd'], points['svf'],
                                         points['slope'], lw_terrain_flag, acc_seconds, t_terrain)
    if wants('SW', 'SW_direct', 'SW_diffuse', 'cos_illumination', 'SW_terrain'):
        out.update(shortwave(surf['ssrd'], surf['sp'], out['p'], solar, points['slope'], points['aspect'],
                             points['svf'], shade, acc_seconds, surf.get('fdir'),
                             radiation.get('diffuse_model', 'isotropic'), radiation.get('albedo', 0.)))
    return out
