"""
S. Filhol, 2025

TopoSCALE downscaling from an ERA5 zarr store to a zarr store of downscaled points.

The ERA5 store (pressure levels z, t, q, u, v and surface fields z_surf, sp, t2m, d2m, tp, ssrd, strd) is read in
blocks of time steps and points. For each block, only the ERA5 nodes surrounding the points of the block are read,
and all points are downscaled at once with the array functions of toposcale_core.py. Results are written to one zarr
store with dimensions (point_name, time), chunked by point and by time block.

Create the ERA5 store from yearly netcdf files with fetch_era5.netcdf_to_zarr().
"""
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr
import zarr
import dask.array as da
from pyproj import Transformer

try:
    from zarr.codecs import BloscCodec
except ImportError:
    from zarr.codecs._blosc import BloscCodec

from TopoPyScale import toposcale_core as core
from TopoPyScale import topo_utils as tu
from TopoPyScale import surface_effect as se
from TopoPyScale import solar_geom as sg
from TopoPyScale.toposcale_core import PRECIP_LAPSE_MAX_FACTOR
from TopoPyScale.provenance import ranges as _runs
from TopoPyScale import variables as tv
from TopoPyScale import wind as wnd
import logging

logger = logging.getLogger(__name__)

PLEV_VARS = ['z', 't', 'q', 'u', 'v']
SURF_VARS = ['z_surf', 'sp', 't2m', 'd2m', 'tp', 'ssrd', 'strd']
SOLAR_VARS = ['mu0', 'SWtoa', 'zenith', 'azimuth', 'elevation', 'sunset']
ACC_VARS = ['tp', 'ssrd', 'strd', 'fdir']   # accumulated over the hours ending at the time stamp
DIRECT_DIFFUSE = ['empirical', 'era5']


def accumulation(era_times, era_attrs, tstep_h):
    """
    How the accumulated fields of an ERA5 store cover the time steps of the downscaling.

    A store holds at each time stamp the accumulation over the accumulation_hours hours ending at the stamp (store
    attribute; 1 h for ERA5 files and for stores written before it was recorded). When the store is finer than the
    time step and its accumulations cover its own steps (an hourly store downscaled at 3 h), the k values of each
    window are summed.

    Args:
        era_times (DatetimeIndex): time axis of the store
        era_attrs (dict): attributes of the store
        tstep_h (int): time step of the downscaling [h]

    Returns:
        k (int): number of stored values summed per time step, acc_hours (int): hours accumulated per time step
    """
    t = pd.DatetimeIndex(era_times)
    step = int(round(np.median(np.diff(t.values)) / np.timedelta64(1, 'h'))) if t.size > 1 else tstep_h
    hours = int(era_attrs.get('accumulation_hours', 1))
    if step < tstep_h and hours == step and tstep_h % step == 0:
        return tstep_h // step, tstep_h
    return 1, hours

varout_default = ['t', 'u', 'v', 'q', 'p', 'tp', 'precip_lapse_rate', 'wd', 'ws', 'w', 'vp', 'cse',
                  'LW', 'SW', 'SW_direct', 'SW_diffuse', 'cos_illumination']

VAR_ATTRS = {
    't': {'units': 'K', 'long_name': 'Temperature', 'standard_name': 'air_temperature'},
    'q': {'units': 'kg kg**-1', 'long_name': 'Specific humidity', 'standard_name': 'specific_humidity'},
    'u': {'units': 'm s**-1', 'long_name': 'U component of wind', 'standard_name': 'eastward_wind'},
    'v': {'units': 'm s**-1', 'long_name': 'V component of wind', 'standard_name': 'northward_wind'},
    'p': {'units': 'Pa', 'long_name': 'Surface air pressure', 'standard_name': 'surface_air_pressure'},
    'ws': {'units': 'm s**-1', 'long_name': 'Wind speed', 'standard_name': 'wind_speed'},
    'wd': {'units': 'rad', 'long_name': 'Wind direction (from), clockwise from north',
           'standard_name': 'wind_from_direction'},
    'precip_lapse_rate': {'units': '1', 'long_name': 'Precipitation elevation adjustment factor (already applied to tp)'},
    'w': {'units': 'kg kg**-1', 'long_name': 'Mixing ratio', 'standard_name': 'humidity_mixing_ratio'},
    'vp': {'units': 'Pa', 'long_name': 'Vapor pressure', 'standard_name': 'water_vapor_partial_pressure_in_air'},
    'cse': {'units': '1', 'long_name': 'Clear sky emissivity'},
    'LW': {'units': 'W m**-2', 'long_name': 'Surface longwave radiation downwards',
           'standard_name': 'surface_downwelling_longwave_flux_in_air'},
    'SW': {'units': 'W m**-2', 'long_name': 'Surface solar radiation downwards',
           'standard_name': 'surface_downwelling_shortwave_flux_in_air'},
    'SW_direct': {'units': 'W m**-2', 'long_name': 'Surface direct solar radiation downwards'},
    'SW_diffuse': {'units': 'W m**-2', 'long_name': 'Surface diffuse solar radiation downwards (sky and terrain)'},
    'SW_terrain': {'units': 'W m**-2', 'long_name': 'Solar radiation reflected by the surrounding terrain (part of '
                                                    'SW_diffuse)'},
    'cos_illumination': {'units': '1', 'long_name': 'Cosine of the solar illumination angle on the slope'},
    't_pl': {'units': 'K', 'long_name': 'Pressure-level temperature before the surface-effect correction'},
    'dT_surf': {'units': 'K', 'long_name': 'ERA5 surface effect on temperature: t2m - T_pl at the ERA5 surface'},
    'dTd_surf': {'units': 'K', 'long_name': 'ERA5 surface effect on dew point: d2m - Td_pl at the ERA5 surface'},
}
SURFACE_DIAGNOSTICS = ['t_pl', 'dT_surf', 'dTd_surf']


def tp_attrs(tstep_h):
    return {'units': 'mm hr**-1' if tstep_h == 1 else f'mm ({tstep_h} hr)**-1',
            'long_name': f'Precipitation over the {tstep_h} h time step ending at the time stamp',
            'standard_name': 'precipitation_amount'}


def phase_attrs(v, tstep_h, phase):
    """Attributes of snowfall and rainfall: the unit of tp, and the split that made them."""
    attrs = tp_attrs(tstep_h)
    what = {'snowfall': 'Snowfall', 'rainfall': 'Rainfall'}[v]
    attrs.update(long_name=f'{what} (water equivalent) over the {tstep_h} h time step ending at the time stamp',
                 standard_name=f'{v}_amount')
    p = dict(phase or {})
    temp = 'wet-bulb temperature' if p.get('method') == 'wet_bulb' else 'air temperature'
    note = (f'tp split on the {temp}: all snow below {p.get("t_snow", -0.5):g} degC, all rain above '
            f'{p.get("t_rain", 2.5):g} degC, linear in between')
    if p.get('method') == 'wet_bulb':
        note += f'; all rain above an air temperature of {p.get("t_air_max", 4.):g} degC'
    attrs['comment'] = note + ' (toposcale.precip_phase)'
    return attrs


class ClimateDownscaler:
    """
    Downscale an ERA5 zarr store to a list of points.

    Args:
        era5_zarr_path (str): path to the ERA5 zarr store (see era5_store and fetch_era5.netcdf_to_zarr). z_surf may
            be static (latitude, longitude) or given at every time step
        output_path (str): directory of the output store
        df_centroids (dataframe): points with point_name, x, y, lat, lon, elevation, slope, aspect, svf
        da_horizon (dataarray): horizon angles [rad] of the points (azimuth, point_name), from
            topo_param.compute_horizon_points, or of the DEM grid (azimuth, y, x), taken at the nearest pixel
        ds_solar (dataset): precomputed solar geometry (point_name, time), from solar_geom.get_solar_geom. None
            (recommended): the solar geometry of each block of points and time steps is computed when the block is
            downscaled, from the coordinates of the points, without holding it for the whole period in memory
        target_EPSG (int): EPSG code of x, y
        start_date, end_date (str): period to downscale (end_date included)
        tstep (str): '1h', '3h' or '6h'
        times (DatetimeIndex): time steps to downscale, instead of start_date and end_date: a part of an existing
            store (see time_offset)
        time_offset (int): position of the first time step in the output store, which already exists and covers the
            time steps (see extend_store). 0 for a store created by setup_output_store()
        varout (list): variables to store, default varout_default
        interp_method (str): 'idw' or 'linear'
        lw_terrain_flag (bool): add the longwave emitted by the surrounding terrain
        precip_lapse_rate_flag (bool): apply the precipitation elevation factor
        surface_effect (dict): surface-effect correction, from surface_effect.setup() (None: off). Its diagnostics
            t_pl, dT_surf and dTd_surf are added to the outputs when 'diagnostics' is true
        store_name (str): name of the output zarr store, default 'down.zarr'
        precip_lapse_rate_max_factor (float): bound of the precipitation elevation factor
        point_block (int): number of points processed together, also the shard size of the output store along points
        time_block (int): number of time steps processed together, also the chunk size of the output store along time.
            Default: one year
        max_box_mb (float): the ERA5 nodes around all points are read once per time block if they fit in this
            memory (MB), otherwise once per point block
        shading_substeps (int): sub-steps of the radiation accumulation window at which terrain shading is tested;
            the direct beam is scaled by the sunlit fraction of the window (1: one test at the centre, all or
            nothing). Default: solar_substeps (or the solar_substeps of ds_solar)
        accumulation_window (str): window over which the radiation fluxes are accumulated, ending at the time stamp.
            Default: the hours the accumulated fields cover per time step (see accumulation(): the time step for
            stores of window sums or hourly stores, 1 h for stores sampling the hourly ERA5 accumulations). Used when
            ds_solar is None
        solar_substeps (int): sub-steps of the window averaged for the top-of-atmosphere irradiance. Default 6
        solar_method (str): pvlib solar position method, default 'nrel_numpy' (vectorized)
        solar_constant (float): total solar irradiance at 1 AU [W m-2]
        direct_diffuse (str): direct/diffuse split of the ERA5 shortwave: 'empirical' (default, from the clearness
            index, Ruiz-Arias et al. 2010) or 'era5' (the direct radiation fdir of the store)
        lw_terrain_temperature: temperature of the terrain emitting longwave to the point (lw_terrain_flag): 'air'
            (default, the air temperature at the point), 'fixed' (273.15 K), a value [K], or a DataArray
            (point_name, time) [K], e.g. surface temperatures of a snow model
        diffuse_model (str): 'isotropic' (default) or 'hay_davies' (circumsolar part from the sun direction)
        terrain_albedo: albedo of the surrounding terrain reflecting shortwave to the point: 0 (default, off), a
            value, or a DataArray (point_name, time), e.g. snow albedo of a snow model. Adds the output SW_terrain
        wind (dict): wind options from wind.setup() (None: pressure-level wind). Blending needs u10 and v10 in the
            ERA5 store
        precip_phase (dict): split of the precipitation into snowfall and rainfall, stored with tp: 'method'
            ('wet_bulb' or 'air_temperature'), 't_snow', 't_rain', 't_air_max' [deg C] (toposcale_core.precip_phase).
            None, or method 'none': no split
    """

    def __init__(self,
                 era5_zarr_path,
                 output_path,
                 df_centroids,
                 da_horizon,
                 ds_solar,
                 target_EPSG,
                 start_date,
                 end_date,
                 tstep,
                 varout=None,
                 interp_method='idw',
                 lw_terrain_flag=True,
                 precip_lapse_rate_flag=False,
                 store_name='down.zarr',
                 precip_lapse_rate_max_factor=PRECIP_LAPSE_MAX_FACTOR,
                 point_block=100,
                 time_block=None,
                 max_box_mb=2000,
                 surface_effect=None,
                 shading_substeps=None,
                 accumulation_window=None,
                 solar_substeps=6,
                 solar_method='nrel_numpy',
                 solar_constant=sg.S0_DEFAULT,
                 direct_diffuse='empirical',
                 lw_terrain_temperature='air',
                 diffuse_model='isotropic',
                 terrain_albedo=0.,
                 wind=None,
                 times=None,
                 time_offset=0,
                 precip_phase=None):

        store_name = store_name or 'down.zarr'
        if not str(store_name).endswith('.zarr'):
            raise ValueError('store_name must end with .zarr')

        self.ERA = xr.open_zarr(str(era5_zarr_path))
        self.direct_diffuse = direct_diffuse or 'empirical'
        if self.direct_diffuse not in DIRECT_DIFFUSE:
            raise ValueError(f'direct_diffuse {direct_diffuse} not supported, use {" or ".join(DIRECT_DIFFUSE)}')
        self.wind = wind
        phase = dict(precip_phase or {})
        method = str(phase.pop('method', 'none') or 'none').lower()
        if method not in ('none',) + core.PHASE_METHODS:
            raise ValueError(f'precip_phase method {method!r} is not one of none, {", ".join(core.PHASE_METHODS)}')
        self.phase = None if method == 'none' else dict(phase, method=method)
        # what the variables to store take (variables.py): ERA5 fields, DEM parameters, solar geometry
        albedo = 0. if terrain_albedo is None else terrain_albedo
        self.needs = tv.resolve(
            varout, surface_effect=surface_effect is not None and surface_effect.get('weight') is not None,
            diagnostics=surface_effect is not None and bool(surface_effect.get('diagnostics')),
            wind_blend=wind is not None and wind.get('blend') is not None,
            wind_terrain='none' if wind is None else wind.get('terrain', 'none'),
            direct_diffuse=self.direct_diffuse, terrain_albedo=isinstance(albedo, xr.DataArray) or albedo > 0,
            precip_phase=method)
        self.plev_vars, self.surf_vars = self.needs.plev, self.needs.surf
        missing = [v for v in self.plev_vars + self.surf_vars if v not in self.ERA]
        if missing:
            hint = ''
            if 'fdir' in missing:
                hint += (' (direct_diffuse: era5 needs the direct solar radiation: run get_era5() with '
                         'toposcale.direct_diffuse: era5 to add it)')
            if 'u10' in missing or 'v10' in missing:
                hint += (' (wind_downscaling.surface_blend needs the ERA5 10 m wind: run get_era5() with the option '
                         'set to add it)')
            raise ValueError(f'Variables {missing} missing from the ERA5 store {era5_zarr_path}{hint}')
        if 'level' in self.ERA.dims:
            self.ERA = self.ERA.sortby('level')  # level=-1 must be the lowest in altitude
            self.level_hpa = self.ERA.level.values.astype(float)
        else:
            self.level_hpa = np.array([])

        tstep_dict = {'1h': 1, '3h': 3, '6h': 6}
        self.tstep_h = tstep_dict.get(tstep)
        if self.tstep_h is None:
            raise ValueError(f'tstep {tstep} not supported, use 1h, 3h or 6h')
        if times is not None:
            self.tvec = pd.DatetimeIndex(times)
        else:
            self.tvec = pd.date_range(start_date, pd.to_datetime(end_date) + pd.to_timedelta('1D'), freq=tstep,
                                      inclusive='left')
        self.time_offset = int(time_offset)
        era_times = pd.DatetimeIndex(self.ERA.time.values)
        self.era_time_index = self._time_index(era_times, 'ERA5 store')
        self.acc_sum, self.acc_hours = accumulation(era_times, self.ERA.attrs, self.tstep_h)
        if self.acc_sum > 1:
            # indices of the stored values of each window, -1 before the start of the store
            offsets = pd.to_timedelta(np.arange(self.acc_sum - 1, -1, -1) * (self.tstep_h // self.acc_sum), unit='h')
            self.acc_index = era_times.get_indexer((self.tvec.values[:, None] - offsets.values[None, :]).ravel()) \
                .reshape(self.tvec.size, self.acc_sum)
            if (self.acc_index < 0).any():
                logger.warning(f'The first accumulation window starts before the ERA5 store: its precipitation and '
                               f'radiation are scaled from the {int((self.acc_index[0] >= 0).sum())} of '
                               f'{self.acc_sum} values available')
            logger.info(f'---> Accumulated fields (tp, ssrd, strd): sums of {self.acc_sum} values of the store per '
                        f'{self.tstep_h} h time step')
        elif self.acc_hours < self.tstep_h:
            logger.warning(f'The accumulated fields of the ERA5 store cover {self.acc_hours} h of each {self.tstep_h} h '
                           f'time step: precipitation is the last {self.acc_hours} h scaled by '
                           f'{self.tstep_h / self.acc_hours:g}, and radiation the mean of the last {self.acc_hours} h. '
                           f'Fetch the store again (window sums) or downscale an hourly store')
        if accumulation_window is None:
            accumulation_window = f'{self.acc_hours}h'
        elif pd.Timedelta(accumulation_window) != pd.Timedelta(f'{self.acc_hours}h'):
            logger.warning(f'accumulation_window {accumulation_window} differs from the {self.acc_hours} h the '
                           f'accumulated fields of the ERA5 store cover per time step')

        self.df = df_centroids.reset_index(drop=True).copy()
        self.df['point_name'] = self.df.point_name.astype(str)
        self.target_EPSG = target_EPSG
        transformer = Transformer.from_crs('epsg:4326', f'epsg:{target_EPSG}', always_xy=True)
        self.ilat, self.ilon, self.weights = core.neighbours(self.df, self.ERA.latitude.values,
                                                              self.ERA.longitude.values, transformer, interp_method)
        # DEM parameters the variables take (a point without a parameter not needed gets NaN)
        nan = np.full(len(self.df), np.nan)
        for k in ['slope', 'aspect', 'svf']:
            if k in self.needs.dem and k not in self.df:
                raise ValueError(f'The points have no {k}: compute the DEM parameters again (it is needed by '
                                 f'{", ".join(self.needs.targets)})')
        self.points = {k: self.df[k].values.astype(float) if k in self.df else nan
                       for k in ['elevation', 'slope', 'aspect', 'svf']}

        self.lon, self.lat, _ = sg.point_coordinates(self.df, target_EPSG)
        self.points['lat'] = self.lat   # season of the precipitation coefficients in each hemisphere
        self.ds_solar = None
        self.solar = self.needs.solar
        if self.solar:
            # horizon profile of each point, sorted by azimuth
            hp = tu.horizon_at_points(da_horizon, self.df).sortby('azimuth')
            self.horizon_azimuth = hp.azimuth.values
            self.horizon_profiles = np.asarray(hp.transpose('point', 'azimuth').values, dtype=float)
        if not self.solar:
            self.solar_attrs = {}
        elif ds_solar is None:
            # solar geometry computed block by block: only its time terms are kept for the whole period
            self.solar_terms = sg.window_terms(self.tvec, accumulation_window, solar_substeps)
            self.solar_method = solar_method or 'nrel_numpy'
            self.solar_constant = float(solar_constant or sg.S0_DEFAULT)
            window = self.solar_terms['window']
            self.solar_attrs = {'accumulation_window': str(accumulation_window),
                                'solar_geometry_time_offset': f'-{window / 2}',
                                'solar_substeps': self.solar_terms['n_sub'],
                                'solar_constant': self.solar_constant,
                                'solar_position_method': self.solar_method}
            default_substeps = solar_substeps
        else:
            sol = ds_solar.assign_coords(point_name=tu.as_str(ds_solar.point_name.values))
            absent = sorted(set(self.df.point_name) - set(sol.point_name.values))
            if absent:
                raise ValueError(f'Points {absent[:5]} missing from ds_solar')
            self.ds_solar = sol
            self.solar_point_index = pd.Index(sol.point_name.values).get_indexer(self.df.point_name)
            self.solar_time_index = self._time_index(pd.DatetimeIndex(sol.time.values), 'ds_solar')
            self._solar_lock = threading.Lock()  # HDF5 files are not safe to read from several threads
            if 'accumulation_window' in sol.attrs:
                window = pd.Timedelta(sol.attrs['accumulation_window'])
            elif 'solar_geometry_time_offset' in sol.attrs:
                window = 2 * pd.Timedelta(str(sol.attrs['solar_geometry_time_offset']).lstrip('-'))
            else:
                window = pd.Timedelta(0)
            self.solar_attrs = {k: sol.attrs[k] for k in ['accumulation_window', 'solar_geometry_time_offset',
                                                          'solar_substeps', 'solar_constant', 'solar_position_method']
                                if k in sol.attrs}
            self.solar_attrs.setdefault('solar_geometry_time_offset', 'unknown')
            default_substeps = sol.attrs.get('solar_substeps', 6)
        if self.solar:
            self._setup_shading(window, default_substeps if shading_substeps is None else shading_substeps)

        self.lw_terrain_flag = lw_terrain_flag
        if diffuse_model not in core.DIFFUSE_MODELS:
            raise ValueError(f'diffuse_model {diffuse_model} not supported, use {" or ".join(core.DIFFUSE_MODELS)}')
        if isinstance(lw_terrain_temperature, str) and lw_terrain_temperature not in ('air', 'fixed'):
            raise ValueError(f"lw_terrain_temperature {lw_terrain_temperature} not supported: 'air', 'fixed', a "
                             f"temperature [K] or a DataArray (point_name, time)")
        self.radiation = {'lw_terrain_temperature': self._field(lw_terrain_temperature, 'lw_terrain_temperature'),
                          'diffuse_model': diffuse_model,
                          'albedo': self._field(0. if terrain_albedo is None else terrain_albedo, 'terrain_albedo')}
        self.precip_lapse_rate_flag = precip_lapse_rate_flag
        self.precip_lapse_rate_max_factor = precip_lapse_rate_max_factor or PRECIP_LAPSE_MAX_FACTOR
        self.varout = list(self.needs.targets)
        self.surface = None if surface_effect is None else dict(surface_effect)
        if self.surface is not None and self.surface.get('beta_coef'):
            self.surface['beta'] = se.beta_t(self.tvec, **self.surface['beta_coef'])
        self.point_block = int(point_block)
        # also the chunk size along time of the store, not bounded by the period: a store extended later fills it
        self.time_block = int(time_block) if time_block else int(round(365 * 24 / self.tstep_h))
        self.output_path = Path(output_path)
        self.store = self.output_path / store_name

        self.max_box_mb = max_box_mb
        # contiguous blocks of points: each block fills whole shards of the output store
        npts = len(self.df)
        self.point_block = min(self.point_block, npts)
        self.point_blocks = [(s, min(s + self.point_block, npts)) for s in range(0, npts, self.point_block)]
        # blocks of time steps ending on the chunks of the store (positions time_offset + t)
        tb, off, nt = self.time_block, self.time_offset, self.tvec.size
        edges = sorted({0, nt} | {k * tb - off for k in range(off // tb + 1, (off + nt - 1) // tb + 1)})
        self.time_blocks = [(a, b) for a, b in zip(edges[:-1], edges[1:]) if b > a]

    def _field(self, value, name):
        """A scalar option, or a DataArray (point_name, time) aligned on the points and time steps."""
        if not isinstance(value, xr.DataArray):
            return value
        da_ = value.assign_coords(point_name=tu.as_str(value.point_name.values))
        missing = sorted(set(self.df.point_name) - set(da_.point_name.values))
        if missing:
            raise ValueError(f'{name}: points {missing[:5]} missing')
        da_ = da_.sel(point_name=self.df.point_name.values)
        self._time_index(pd.DatetimeIndex(da_.time.values), name)
        return da_.sel(time=self.tvec).transpose('time', 'point_name')

    def _wind(self, p0, p1):
        """Wind options of points p0:p1."""
        if self.wind is None:
            return None
        return {k: (v[p0:p1] if k in wnd.POINT_KEYS and v is not None else v) for k, v in self.wind.items()}

    def _radiation(self, p0, p1, t0, t1):
        """Radiation options of points p0:p1 and time steps t0:t1."""
        return {k: (np.asarray(v[t0:t1, p0:p1].values, dtype=float) if isinstance(v, xr.DataArray) else v)
                for k, v in self.radiation.items()}

    def _time_index(self, available, name):
        idx = available.get_indexer(self.tvec)
        if (idx < 0).any():
            miss = self.tvec[idx < 0]
            raise ValueError(f'{miss.size} time steps missing from the {name} (first: {miss[0]}). '
                             f'Available: {available.min()} to {available.max()}')
        return idx

    # -----------------------------------------------------------------------------------------------------------------
    def setup_output_store(self):
        """Create the output store: coordinates, attributes and empty variables chunked (1 point, time_block)."""
        self.output_path.mkdir(parents=True, exist_ok=True)
        npts, nt = len(self.df), self.tvec.size
        coords = {'point_name': self.df.point_name.values.astype(str), 'time': self.tvec}
        for c in ['point_ind', 'x', 'y', 'lat', 'lon', 'elevation', 'slope', 'aspect', 'svf']:
            if c in self.df:
                coords[c] = ('point_name', self.df[c].values)
        data = {v: (('point_name', 'time'), da.zeros((npts, nt), dtype='float32',
                                                      chunks=(self.point_block, self.time_block)))
                for v in self.varout}
        ds = xr.Dataset(data, coords=coords)
        for v in self.varout:
            ds[v].attrs = tp_attrs(self.tstep_h) if v == 'tp' else \
                phase_attrs(v, self.tstep_h, self.phase) if v in tv.PHASE else VAR_ATTRS.get(v, {})
        ver = tu.get_versionning()
        ds.attrs = {'title': 'Downscaled timeseries with TopoPyScale',
                    'created with': 'TopoPyScale, see more at https://topopyscale.readthedocs.io',
                    'package_version': ver.get('package_version'), 'git_commit': ver.get('git_commit'),
                    'url_TopoPyScale': 'https://github.com/ArcticSnow/TopoPyScale',
                    'date_created': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
                    'accumulation_hours': int(self.acc_hours),
                    'direct_diffuse': self.direct_diffuse,
                    'diffuse_model': self.radiation['diffuse_model'],
                    'wind_surface_blend': ('none' if self.wind is None or self.wind.get('blend') is None
                                           else f'{np.min(self.wind["blend"]):.2f} to {np.max(self.wind["blend"]):.2f}'),
                    'wind_terrain': 'none' if self.wind is None else self.wind.get('terrain', 'none'),
                    'lw_terrain_temperature': (str(self.radiation['lw_terrain_temperature'])
                                               if not isinstance(self.radiation['lw_terrain_temperature'],
                                                                 xr.DataArray) else 'given (point_name, time)'),
                    'terrain_albedo': (float(self.radiation['albedo'])
                                       if not isinstance(self.radiation['albedo'], xr.DataArray)
                                       else 'given (point_name, time)'),
                    **{k: (int(v) if isinstance(v, (np.integer,)) else v) for k, v in self.solar_attrs.items()}}
        comp = BloscCodec(cname='lz4', clevel=5, shuffle='bitshuffle', blocksize=0)
        # chunks of up to 10 points x time block, grouped in shards of point_block points: each block writes whole
        # shards (few files, few writes) and reading the time series of one point only reads a small chunk
        chunk_p = max(d for d in range(1, min(10, self.point_block) + 1) if self.point_block % d == 0)
        encoding = {v: {'compressors': comp, 'chunks': (chunk_p, self.time_block),
                        'shards': (self.point_block, self.time_block)} for v in self.varout}
        ds.to_zarr(self.store, mode='w', compute=False, zarr_format=3, encoding=encoding)

    def _setup_shading(self, window, n_substeps):
        """Sun positions of the shading sub-steps of the accumulation window: time terms for every time step."""
        self.shading_substeps = int(n_substeps or 1) if window > pd.Timedelta(0) else 1
        if self.shading_substeps < 2:
            return
        if self.ds_solar is None and self.solar_terms['n_sub'] == self.shading_substeps:
            self.shading_terms = {k: self.solar_terms['sub'][k] for k in ['v', 'alpha', 'delta']}
            return
        offsets = sg.substep_offsets(window, self.shading_substeps)
        t = self.tvec.tz_localize('UTC')
        t_sub = pd.DatetimeIndex((t.values[:, None] + offsets.values[None, :]).ravel()).tz_localize('UTC')
        terms = sg.spa_time_terms(t_sub)
        self.shading_terms = {k: np.asarray(terms[k]).reshape(t.size, self.shading_substeps)
                              for k in ['v', 'alpha', 'delta']}

    def _shade(self, p0, p1, t0, t1, solar):
        """
        Shaded fraction of the direct beam, (time, point): share of the accumulation window during which the sun is
        behind the local horizon, each sub-step weighted by the direct beam it brings to the slope. Only terrain
        shading: sub-steps with the sun below the astronomical horizon do not count.
        """
        prof = self.horizon_profiles[p0:p1]
        mid = core.horizon_at_sun(prof, self.horizon_azimuth, solar['azimuth']) > solar['elevation']
        if self.shading_substeps < 2:
            return mid
        slope, aspect = self.points['slope'][p0:p1], self.points['aspect'][p0:p1]
        lat, lon = self.lat[p0:p1], self.lon[p0:p1]
        wsum = np.zeros(mid.shape)
        wlit = np.zeros(mid.shape)
        for k in range(self.shading_substeps):
            terms = {v: a[t0:t1, k] for v, a in self.shading_terms.items()}
            elev, az = sg.sun_geocentric(terms, lat, lon)
            cos_i = np.sin(elev) * np.cos(slope) + np.cos(elev) * np.sin(slope) * np.cos(az - aspect)
            w = np.where(elev > 0, np.maximum(cos_i, 0.), 0.)
            wsum += w
            wlit += w * (elev > core.horizon_at_sun(prof, self.horizon_azimuth, az))
        with np.errstate(invalid='ignore', divide='ignore'):
            return np.where(wsum > 0, 1. - wlit / wsum, mid.astype(float))

    def _read_solar(self, p0, p1, t0, t1):
        """Solar geometry of points p0:p1 for time steps t0:t1, (time, point) arrays."""
        if self.ds_solar is None:
            return sg.solar_block(self.solar_terms, self.lon[p0:p1], self.lat[p0:p1], self.points['elevation'][p0:p1],
                                  t0, t1, method=self.solar_method, solar_constant=self.solar_constant)
        tsl = self.solar_time_index[t0:t1]
        with self._solar_lock:
            sol = self.ds_solar[SOLAR_VARS].isel(point_name=self.solar_point_index[p0:p1], time=tsl).load()
        out = {v: np.asarray(sol[v].transpose('time', 'point_name').values) for v in SOLAR_VARS}
        out['sunset'] = out['sunset'].astype(bool)
        for v in SOLAR_VARS[:-1]:
            out[v] = out[v].astype(float)
        return out

    def _box(self, p0, p1):
        """Slices of the ERA5 nodes needed by points p0:p1."""
        ilat, ilon = self.ilat[p0:p1], self.ilon[p0:p1]
        return slice(ilat.min(), ilat.max() + 1), slice(ilon.min(), ilon.max() + 1)

    def _read_era(self, t0, t1, box):
        """Read the ERA5 variables for time steps t0:t1 on a box of nodes, as float64 numpy arrays."""
        tidx = self.era_time_index[t0:t1]
        tsel = slice(tidx[0], tidx[-1] + 1) if np.all(np.diff(tidx) == 1) else tidx
        sub = self.ERA[self.plev_vars + self.surf_vars].isel(time=tsel, latitude=box[0], longitude=box[1])
        era = {v: np.asarray(sub[v].transpose('time', 'level', 'latitude', 'longitude').values, dtype=float)
               for v in self.plev_vars}
        nt = sub.sizes['time']
        for v in self.surf_vars:
            if v in ACC_VARS and self.acc_sum > 1:
                era[v] = self._read_sums(v, t0, t1, box)
            elif 'time' in sub[v].dims:
                era[v] = np.asarray(sub[v].transpose('time', 'latitude', 'longitude').values, dtype=float)
            else:   # static field (z_surf of the stores written by era5_store)
                field = np.asarray(sub[v].transpose('latitude', 'longitude').values, dtype=float)
                era[v] = np.broadcast_to(field, (nt,) + field.shape)
        return era, box

    def _read_sums(self, v, t0, t1, box):
        """Sums of the acc_sum stored values of each window of time steps t0:t1 (partial windows rescaled)."""
        idx = self.acc_index[t0:t1]
        valid = idx >= 0
        lo, hi = int(idx[valid].min()), int(idx.max()) + 1
        arr = np.asarray(self.ERA[v].isel(time=slice(lo, hi), latitude=box[0], longitude=box[1])
                         .transpose('time', 'latitude', 'longitude').values, dtype=float)
        vals = arr[np.where(valid, idx - lo, 0)] * valid[:, :, None, None]
        return vals.sum(axis=1) * (self.acc_sum / valid.sum(axis=1))[:, None, None]

    def _box_mb(self, box, nt):
        cells = (box[0].stop - box[0].start) * (box[1].stop - box[1].start)
        n_acc = len([v for v in self.surf_vars if v in ACC_VARS])
        n_fields = len(self.plev_vars) * self.level_hpa.size + len(self.surf_vars) + n_acc * (self.acc_sum - 1)
        return nt * cells * n_fields * 8 / 1e6

    def process_block(self, p0, p1, t0, t1, era=None):
        """
        Downscale points p0:p1 (positions in df_centroids) for time steps t0:t1 and write them to the store.

        Args:
            era (tuple): optional (arrays, box) already read by _read_era() on a box containing the points
        """
        if era is None:
            era = self._read_era(t0, t1, self._box(p0, p1))
        fields, box = era
        W = core.weight_matrix(self.ilat[p0:p1] - box[0].start, self.ilon[p0:p1] - box[1].start,
                               self.weights[p0:p1], box[0].stop - box[0].start, box[1].stop - box[1].start)
        plev = {v: core.apply_weights(fields[v], W) for v in self.plev_vars}
        surf = {v: core.apply_weights(fields[v], W) for v in self.surf_vars}
        solar = self._read_solar(p0, p1, t0, t1) if self.solar else None
        shade = self._shade(p0, p1, t0, t1, solar) if self.solar else None
        points = {k: v[p0:p1] for k, v in self.points.items()}
        surface = None
        if self.surface is not None:
            beta = self.surface.get('beta', 0.)
            surface = dict(self.surface, beta=beta[t0:t1] if np.ndim(beta) else beta,
                           weight=None if self.surface.get('weight') is None else self.surface['weight'][p0:p1])
        out = core.downscale_block(plev, surf, self.level_hpa, self.tvec[t0:t1].month.values, points, solar, shade,
                                   self.tstep_h, self.lw_terrain_flag, self.precip_lapse_rate_flag,
                                   self.precip_lapse_rate_max_factor, surface, acc_hours=self.acc_hours,
                                   radiation=self._radiation(p0, p1, t0, t1), wind=self._wind(p0, p1),
                                   compute=self.needs.compute, phase=self.phase)
        group = zarr.open_group(str(self.store), mode='r+')
        s0, s1 = self.time_offset + t0, self.time_offset + t1
        for v in self.varout:
            group[v][p0:p1, s0:s1] = out[v].T.astype('float32')
        return (p1 - p0) * (t1 - t0)

    def downscale(self, n_core=1, steps=None, create=True, on_block=None):
        """
        Downscale the points and write them to the output store.

        Args:
            n_core (int): number of threads processing point blocks in parallel. Blocks write disjoint shards.
            steps (array): boolean, the time steps of tvec to downscale. Default: all
            create (bool): create the output store first (setup_output_store). False to write into an existing
                store, at positions time_offset + t
            on_block (callable): called as on_block(t0, t1) once time steps t0:t1 of tvec are written for all points

        Returns:
            dataset: the output store opened with xarray
        """
        start = time.time()
        if create:
            self.setup_output_store()
        steps = np.ones(self.tvec.size, dtype=bool) if steps is None else np.asarray(steps, dtype=bool)
        runs = [(a + t0, b + t0) for t0, t1 in self.time_blocks for a, b in _runs(steps[t0:t1])]
        logger.info(f'---> Downscaling {len(self.df)} points x {int(steps.sum())} time steps '
              f'({len(self.point_blocks)} point blocks x {len(runs)} time blocks)')
        full_box = self._box(0, len(self.df))
        with zarr.config.set({'array.write_empty_chunks': True}), \
                ThreadPoolExecutor(max_workers=max(1, int(n_core or 1))) as pool:
            for t0, t1 in runs:
                era = self._read_era(t0, t1, full_box) if self._box_mb(full_box, t1 - t0) <= self.max_box_mb \
                    else None
                list(pool.map(lambda pb: self.process_block(pb[0], pb[1], t0, t1, era), self.point_blocks))
                if on_block is not None:
                    on_block(t0, t1)
        elapsed = time.time() - start
        logger.info(f'---> Downscaling finished in {elapsed:.1f} s ({elapsed / len(self.df):.3f} s per point)')
        return tu.open_downscaled_store(self.store)


def store_layout(store):
    """
    Shard sizes (points, time steps) of a store of downscaled points: blocks that write into it must use them, so
    that each thread writes its own shards.
    """
    group = zarr.open_group(str(store), mode='r', use_consolidated=False)
    for name, arr in group.arrays():
        if arr.ndim == 2:
            shards = arr.shards or arr.chunks
            return int(shards[0]), int(shards[1])
    raise ValueError(f'{store} holds no downscaled variable')


def extend_store(store, times):
    """
    Extend a store of downscaled points to the time steps times (after its last one): its variables get empty
    values for them, its attributes are kept.
    """
    times = pd.DatetimeIndex(times)
    with xr.open_zarr(str(store)) as ds:
        last = pd.Timestamp(ds.time.values[-1])
        new = times[times > last]
        if new.size == 0:
            return 0
        block = {v: (ds[v].dims, da.zeros(tuple(new.size if d == 'time' else ds.sizes[d] for d in ds[v].dims),
                                           dtype=ds[v].dtype))
                 for v in ds.data_vars if 'time' in ds[v].dims}
        attrs = dict(ds.attrs)
        var_attrs = {v: dict(ds[v].attrs) for v in block}
    ext = xr.Dataset(block, coords={'time': new}, attrs=attrs)
    for v, a in var_attrs.items():
        ext[v].attrs = a
    ext.to_zarr(str(store), mode='a', append_dim='time', compute=False, zarr_format=3)
    logger.info(f'---> {Path(store).name} extended by {new.size} time steps, to {new[-1]}')
    return new.size
