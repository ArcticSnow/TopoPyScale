"""
ERA5 from Google's public archive (era5_google.py, fetch_era5.fetch_era5_to_zarr with source='google'), against a
miniature tree of raw files with the layout of gcp-public-data-arco-era5/raw: one file per day, variable and level.
The first day has netCDF-3 files as the CDS wrote them (int16 packed, time a record dimension, CDF-1 and CDF-2), the
second netCDF-4 files of the current CDS (valid_time, pressure_level, number, expver). Values encode the variable,
time, level and position, so the time mapping and the subsetting can be checked exactly. The archive itself is not
reachable from the test machines.
"""
import contextlib
import functools
import http.server
import io
import threading
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from TopoPyScale import era5_google as eg
from TopoPyScale import fetch_era5 as fe
from test_gdex import RangeHandler

LAT = np.arange(64.0, 53.99, -0.25)                                   # descending, as the archive
LON = np.r_[np.arange(0, 2.01, 0.25), np.arange(358.0, 359.99, 0.25)]  # 0..360, near Greenwich only
LON_GLOBAL = np.arange(0, 360, 0.25)
REF = pd.Timestamp('2020-01-01')
DAYS = pd.date_range('2020-01-31', '2020-02-01', freq='D')
BOX = dict(latN=59.6, latS=58.4, lonE=0.6, lonW=-0.6)                  # across the Greenwich meridian
LEVELS = [500, 700, 850, 1000]
PLEV = {'geopotential': 'z', 'temperature': 't', 'u_component_of_wind': 'u', 'v_component_of_wind': 'v',
        'specific_humidity': 'q'}
SURF = {'2m_temperature': 't2m', '2m_dewpoint_temperature': 'd2m', 'surface_pressure': 'sp',
        'total_precipitation': 'tp', 'surface_solar_radiation_downwards': 'ssrd',
        'surface_thermal_radiation_downwards': 'strd'}
CODE = {name: i + 1 for i, name in enumerate(list(PLEV.values()) + list(SURF.values()))}


def value(var, time, level=0., lat=LAT, lon=LON):
    """Synthetic field (time, latitude, longitude): variable, valid time, level and position are recoverable."""
    hours = (pd.DatetimeIndex(np.atleast_1d(time)) - REF) / pd.Timedelta('1h')
    return (100 * CODE[var] + 0.01 * hours.values[:, None, None] + level / 1000 + np.asarray(lat)[None, :, None] / 10
            + np.mod(lon, 360)[None, None, :] / 1000)


def classic(name, times, data, lat, lon, path, cdf2=False, record=True):
    """netCDF-3 file of the CDS: int16 packed, time in hours since 1900 (a record dimension)."""
    lo, hi = data.min(), data.max()
    da = xr.DataArray(data, dims=['time', 'latitude', 'longitude'],
                      coords={'time': times, 'latitude': lat.astype('float32'), 'longitude': lon.astype('float32')},
                      name=name, attrs={'units': 'K', 'long_name': name})
    encoding = {name: {'dtype': 'int16', 'scale_factor': (hi - lo) / 64000, 'add_offset': (hi + lo) / 2,
                       '_FillValue': np.int16(-32767), 'missing_value': np.int16(-32767)},
                'time': {'units': 'hours since 1900-01-01 00:00:00.0', 'dtype': 'int32', 'calendar': 'gregorian'}}
    path.parent.mkdir(parents=True, exist_ok=True)
    da.to_dataset().assign_attrs(Conventions='CF-1.6', history='CDS').to_netcdf(
        path, format='NETCDF3_64BIT' if cdf2 else 'NETCDF3_CLASSIC', engine='netcdf4' if cdf2 else 'scipy',
        encoding=encoding, unlimited_dims=['time'] if record else [])


def hdf5(name, times, data, lat, lon, path, level=None):
    """netCDF-4 file of the current CDS: valid_time, a pressure_level dimension, number and expver coordinates."""
    dims = ['valid_time', 'latitude', 'longitude']
    coords = {'valid_time': times, 'latitude': lat, 'longitude': lon, 'number': 0, 'expver': ('valid_time',
                                                                                              ['0001'] * len(times))}
    if level is not None:
        data, dims = data[:, None], ['valid_time', 'pressure_level', 'latitude', 'longitude']
        coords['pressure_level'] = [float(level)]
    da = xr.DataArray(data.astype('float32'), dims=dims, coords=coords, name=name)
    path.parent.mkdir(parents=True, exist_ok=True)
    da.to_dataset().to_netcdf(path, engine='h5netcdf', encoding={name: {'zlib': True, 'chunksizes': (
        (1, 1) if level is not None else (1,)) + (len(lat), len(lon))}})


def make_raw(root):
    """The days of DAYS, plus the last day before them for the windows of accumulated fields."""
    for k, day in enumerate([DAYS[0] - pd.Timedelta('1D')] + list(DAYS)):
        times = pd.date_range(day, periods=24, freq='1h')
        write = hdf5 if day == DAYS[-1] else functools.partial(classic, cdf2=bool(k % 2))
        for long, short in PLEV.items():
            for level in LEVELS:
                data = value(short, times, level)
                path = eg.file_path(str(root), day, long, level)
                if write is hdf5:
                    hdf5(short, times, data, LAT, LON, Path(path), level)
                else:
                    write(short, times, data, LAT, LON, Path(path))
        for long, short in {**SURF, 'geopotential': 'z'}.items():
            data = np.broadcast_to(1000 * LAT[None, :, None], (24, LAT.size, LON.size)).copy() if short == 'z' \
                else value(short, times)
            # one file with time as a fixed dimension, as some netCDF-3 writers do
            write(short, times, data, LAT, LON, Path(eg.file_path(str(root), day, long)),
                  **({'record': False} if short == 'sp' and write is not hdf5 else {}))
    return root


@pytest.fixture(scope='module')
def raw(tmp_path_factory):
    return make_raw(tmp_path_factory.mktemp('arco') / 'raw')


def serve(directory, handler=RangeHandler):
    """HTTP server of directory, with the list of the body sizes it sends."""
    sent = []

    class Handler(handler):
        def send_header(self, keyword, value):
            if keyword == 'Content-Length' and self.command == 'GET':
                sent.append(int(value))
            super().send_header(keyword, value)

    class Server(http.server.ThreadingHTTPServer):
        request_queue_size = 256      # range requests come by dozens at once: no 1 s SYN retry

    server = Server(('127.0.0.1', 0), functools.partial(Handler, directory=str(directory)))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, f'http://127.0.0.1:{server.server_address[1]}', sent


def fetch(root, workdir, **kw):
    kw = {**dict(step='1h', plevels=[1000, 700, 850], n_workers=1), **kw}
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        store = fe.fetch_era5_to_zarr(DAYS[0], DAYS[-1], workdir, source='google', google_root=str(root),
                                      retry_wait=0, **BOX, **kw)
    return xr.load_dataset(store, engine='zarr')


def check(ds, step_h=1):
    times = pd.date_range(DAYS[0], DAYS[-1] + pd.Timedelta('23h'), freq=f'{step_h}h')
    lat, lon = ds.latitude.values, ds.longitude.values
    np.testing.assert_allclose(lat, [59.5, 59.25, 59.0, 58.75, 58.5])
    np.testing.assert_allclose(lon, [-0.5, -0.25, 0., 0.25, 0.5])
    assert (ds.time.values == times.values).all()
    assert list(ds.level.values) == [700, 850, 1000]
    assert {v for v in ds.data_vars if not v.startswith(('filled_', 'written'))} == \
        {'z', 't', 'u', 'v', 'q', 'z_surf', 't2m', 'd2m', 'sp', 'ssrd', 'strd', 'tp'}
    assert ds.filled_plev.values.all() and ds.filled_surf.values.all()
    for name in PLEV.values():
        got = ds[name].transpose('time', 'level', 'latitude', 'longitude').values
        for i, level in enumerate([700, 850, 1000]):
            np.testing.assert_allclose(got[:, i], value(name, times, level, lat, lon), rtol=1e-6, err_msg=name)
    for name in ['t2m', 'd2m', 'sp']:
        np.testing.assert_allclose(ds[name].transpose('time', 'latitude', 'longitude').values,
                                   value(name, times, 0., lat, lon), rtol=1e-6, err_msg=name)
    # accumulated fields: sums of the hourly accumulations of each time step, from the previous day for the first
    for name in ['ssrd', 'strd', 'tp']:
        expected = sum(value(name, times - pd.Timedelta(f'{h}h'), 0., lat, lon) for h in range(step_h))
        np.testing.assert_allclose(ds[name].transpose('time', 'latitude', 'longitude').values, expected, rtol=1e-6,
                                   err_msg=name)
    assert ds.attrs['accumulation_hours'] == step_h
    np.testing.assert_allclose(ds.z_surf.values, 1000 * lat[:, None] + 0 * lon[None, :], rtol=1e-6)


def test_local_raw_tree(raw, tmp_path):
    check(fetch(raw, tmp_path))
    assert not (tmp_path / 'raw').exists()


def test_remote_over_https_3h(raw, tmp_path):
    pytest.importorskip('aiohttp')
    server, url, _ = serve(raw)
    try:
        ds = fetch(url, tmp_path, step='3h', n_workers=2)
    finally:
        server.shutdown()
    check(ds, step_h=3)


@pytest.mark.parametrize('kind', ['cdf1', 'cdf2', 'fixed_time', 'hdf5'])
def test_read_field_transfers_the_rows_of_the_box(tmp_path, kind):
    """A global file: only the rows of the box are sent, whatever the format; values as xarray reads them."""
    pytest.importorskip('aiohttp')
    times = pd.date_range('2020-01-31', periods=24, freq='1h')
    data = value('t', times, 700., LAT, LON_GLOBAL)
    path = tmp_path / 'f.nc'
    if kind == 'hdf5':
        hdf5('t', times, data, LAT, LON_GLOBAL, path, level=700)
    else:
        classic('t', times, data, LAT, LON_GLOBAL, path, cdf2=kind == 'cdf2', record=kind != 'fixed_time')
    server, url, sent = serve(tmp_path)
    box = (59.6, 58.4, -0.6, 0.6)
    try:
        got = eg.read_field(f'{url}/f.nc', box, times[3:9])
        first = eg.read_field(f'{url}/f.nc', box)
    finally:
        server.shutdown()
    with xr.open_dataset(path) as ds:
        ref = eg._select(ds, box, times[3:9])
    xr.testing.assert_allclose(got, ref)
    np.testing.assert_allclose(got.values, value('t', times[3:9], 700., got.latitude.values, got.longitude.values), rtol=1e-6)
    assert first.dims == ('latitude', 'longitude')
    np.testing.assert_allclose(first.values, got.isel(time=0).values - 0.03, rtol=1e-6)
    if kind != 'hdf5':
        # 5 rows of 1440 int16 at 6 + 1 time steps, with the headers and coordinates: about 5% of the file
        assert sum(sent) < 0.08 * path.stat().st_size, (sum(sent), path.stat().st_size)


def test_whole_file_when_ranges_are_ignored(tmp_path, caplog):
    """A server answering range requests with the whole file: read whole, with a warning."""
    pytest.importorskip('aiohttp')
    times = pd.date_range('2020-01-31', periods=24, freq='1h')
    classic('t', times, value('t', times, 700.), LAT, LON, tmp_path / 'f.nc')

    class NoRanges(RangeHandler):
        def _serve(self, body):
            if 'Range' in self.headers:
                del self.headers['Range']
            super()._serve(body)

    server, url, _ = serve(tmp_path, NoRanges)
    try:
        got = eg.read_field(f'{url}/f.nc', (59.6, 58.4, -0.6, 0.6), times[:2])
    finally:
        server.shutdown()
    np.testing.assert_allclose(got.values, value('t', times[:2], 700., got.latitude.values, got.longitude.values), rtol=1e-6)
    assert 'Reading the whole file' in caplog.text


def test_missing_day_and_time_step(raw, tmp_path):
    pytest.importorskip('aiohttp')
    server, url, _ = serve(raw)
    box = (59.6, 58.4, -0.6, 0.6)
    try:
        with pytest.raises(FileNotFoundError, match='about a week'):
            eg.read_field(eg.file_path(url, '2021-01-01', 'temperature', 700), box, DAYS[:1])
        with pytest.raises(KeyError, match='no time step'):
            eg.read_field(eg.file_path(url, DAYS[0], 'temperature', 700), box, DAYS[1:])
    finally:
        server.shutdown()
    with pytest.raises(KeyError, match='no time step'):
        eg.read_field(eg.file_path(str(raw), DAYS[-1], 'temperature', 700), box, DAYS[:1])


def test_classic_header(tmp_path):
    times = pd.date_range('2020-01-31', periods=24, freq='1h')
    classic('t', times, value('t', times, 700.), LAT, LON, tmp_path / 'f.nc')
    head = eg.Classic((tmp_path / 'f.nc').read_bytes())
    assert head.numrecs == 24 and dict(head.dims) == {'time': 0, 'latitude': LAT.size, 'longitude': LON.size}
    t = head.vars['t']
    assert t['dims'] == ['time', 'latitude', 'longitude'] and t['record'] and t['dtype'] == np.dtype('>i2')
    assert {'scale_factor', 'add_offset', '_FillValue'} <= set(t['attrs'])
    # records: the time value then the field, each padded to 4 bytes
    assert head.recsize == 4 + LAT.size * LON.size * 2 + (LAT.size * LON.size * 2) % 4
    with pytest.raises(eg._Short):
        eg.Classic((tmp_path / 'f.nc').read_bytes()[:40])
    with pytest.raises(ValueError, match='not a classic'):
        eg.Classic(b'\x89HDF\r\n\x1a\n')


def test_roots_and_requests():
    assert eg.google_root() == 'https://storage.googleapis.com/gcp-public-data-arco-era5/raw'
    assert eg.google_root('gs://gcp-public-data-arco-era5/raw/') == eg.GOOGLE_ROOT
    assert eg.file_path('R', '2020-02-01', 'temperature', 850.) == \
        'R/date-variable-pressure_level/2020/02/01/temperature/850.nc'
    assert eg.file_path('R', '2020-02-01', '2m_temperature') == \
        'R/date-variable-single_level/2020/02/01/2m_temperature/surface.nc'
    with pytest.raises(ValueError, match='no total_sky_direct'):
        fe.fetch_era5_to_zarr('2020-01-01', '2020-01-01', 'x', 46, 45, 8, 7, plevels=[700], source='google',
                              surf_variables=['2m_temperature', 'total_sky_direct_solar_radiation_at_surface'])
    with pytest.raises(ValueError, match='reanalysis only'):
        fe.fetch_era5_to_zarr('2020-01-01', '2020-01-01', 'x', 46, 45, 8, 7, plevels=[700], source='google',
                              product='ensemble_members')


def test_fetcher_dispatch(tmp_path, monkeypatch):
    from munch import DefaultMunch
    config = DefaultMunch.fromDict({
        'project': {'climate': 'era5', 'start': pd.Timestamp('2020-01-31'), 'end': pd.Timestamp('2020-02-01'),
                    'extent': {'latN': 59.2, 'latS': 58.8, 'lonW': -0.2, 'lonE': 0.2}},
        'climate': {'path': tmp_path, 'era5': {'product': 'reanalysis', 'timestep': '1h', 'plevels': [700, 850],
                                               'download_threads': 3, 'data_repository': 'google',
                                               'google_root': '/mirror/raw'}},
        'outputs': {'path': tmp_path / 'outputs'}})
    calls = []
    monkeypatch.setattr(fe, 'fetch_era5_to_zarr', lambda *a, **k: calls.append(k))
    with contextlib.redirect_stdout(io.StringIO()):
        fe.FetchERA5(config).go_fetch('all')
    kw, = calls
    assert kw['source'] == 'google' and kw['google_root'] == '/mirror/raw' and kw['n_workers'] == 3
    config.climate.era5.realtime = True
    with pytest.raises(ValueError, match='about a week'):
        with contextlib.redirect_stdout(io.StringIO()):
            fe.FetchERA5(config).go_fetch('all')
