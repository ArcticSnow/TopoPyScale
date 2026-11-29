"""
Wind options: blending with the ERA5 10 m wind, MicroMet terrain factors (Liston and Elder, 2006), subgrid and
downscaling factors of Helbig et al. (2017).
"""
import contextlib
import io

import numpy as np
import pandas as pd
import pytest
import xarray as xr

import synthetic_era5 as syn
from TopoPyScale import topo_scale_zarr as tz
from TopoPyScale import toposcale_core as core
from TopoPyScale import wind as wnd

G = 9.81


def quiet(fun, *args, **kwargs):
    with contextlib.redirect_stdout(io.StringIO()):
        return fun(*args, **kwargs)


def terrain(u, v, slope_deg, aspect_deg, curvature=0., slope_scale=np.deg2rad(120.)):
    u, v = core.wind_terrain(np.array([[u]]), np.array([[v]]), np.deg2rad([slope_deg]), np.deg2rad([aspect_deg]),
                             np.array([curvature]), slope_scale)
    return core.wind_speed_direction(u, v)


def test_micromet_factors():
    # flat open ground: unchanged
    ws, wd = terrain(0., -5., 0., 0.)          # wind from the north
    np.testing.assert_allclose([ws[0, 0], wd[0, 0]], [5., 0.], atol=1e-12)
    # slope facing the wind (north, aspect 180 in the TopoPyScale convention): faster, the lee slower
    omega = np.deg2rad(30.) / np.deg2rad(120.)
    np.testing.assert_allclose(terrain(0., -5., 30., 180.)[0], 5 * (1 + 0.58 * omega))
    np.testing.assert_allclose(terrain(0., -5., 30., 0.)[0], 5 * (1 - 0.58 * omega))
    # ridge (curvature 0.5) faster, hollow slower
    np.testing.assert_allclose(terrain(0., -5., 0., 0., curvature=0.5)[0], 5 * 1.21)
    np.testing.assert_allclose(terrain(0., -5., 0., 0., curvature=-0.5)[0], 5 * 0.79)
    # wind across the slope: no change of speed nor direction; oblique: diverted (Ryan 1977)
    ws, wd = terrain(0., -5., 30., 90.)
    np.testing.assert_allclose([ws[0, 0], np.sin(wd[0, 0]), np.cos(wd[0, 0])], [5., 0., 1.], atol=1e-12)
    ws, wd = terrain(-5 * np.sin(np.pi / 4), -5 * np.cos(np.pi / 4), 30., 90.)   # from the NE on an east slope
    om = np.deg2rad(30.) * np.cos(np.pi / 4 - np.pi / 2) / np.deg2rad(120.)
    np.testing.assert_allclose(wd, np.pi / 4 - 0.5 * om * np.sin(2 * (np.pi / 2 - np.pi / 4)))


def test_curvature_of_hill_valley_and_plane():
    x = np.arange(-2000., 2001., 50.)
    xx, yy = np.meshgrid(x, -x)
    hill = 300 * np.exp(-(xx ** 2 + yy ** 2) / 600. ** 2)
    c = wnd.curvature(hill, 50., 500.)
    assert c[40, 40] > 0 and wnd.curvature(-hill, 50., 500.)[40, 40] < 0
    np.testing.assert_allclose(wnd.curvature(0.2 * xx + 0.1 * yy, 50., 500.)[10:-10, 10:-10], 0., atol=1e-12)


def dem_param(names=None):
    x = np.arange(0., 3001., 30.)
    y = np.arange(3000., -1., -30.)
    xx, yy = np.meshgrid(x, y)
    z = 1500 + 400 * np.exp(-((xx - 1500) ** 2 + (yy - 1500) ** 2) / 500. ** 2)
    gy, gx = np.gradient(z, 30.)
    ds = xr.Dataset({'elevation': (('y', 'x'), z), 'slope': (('y', 'x'), np.arctan(np.hypot(gx, gy)))},
                    coords={'x': x, 'y': y})
    if names is not None:
        ds['point_name'] = (('y', 'x'), np.where(xx < 1500, names[0], names[1]))
    return ds


def test_setup_scales_and_samples_the_curvature():
    df = pd.DataFrame({'point_name': ['top', 'foot'], 'x': [1500., 300.], 'y': [1500., 300.],
                       'slope': [0., 0.], 'aspect': [0., 0.]})
    out = wnd.setup(df, {'terrain': 'liston_elder'}, dem_param(), per_cluster=False)
    assert out['curvature'][0] > 0.4 and abs(out['curvature'][1]) < 0.05
    assert 'blend' not in out and np.allclose(df.wind_curvature, out['curvature'])
    clusters = wnd.setup(df.copy(), {'terrain': 'liston_elder'}, dem_param(['top', 'foot']), per_cluster=True)
    assert np.all(np.abs(clusters['curvature']) <= 0.5) and clusters['curvature'][0] < out['curvature'][0]
    assert wnd.setup(df, {}, None, False) is None
    np.testing.assert_allclose(wnd.setup(df, {'surface_blend': 0.3}, None, False)['blend'], 0.3)
    surface = {'weight': np.array([1.3, 0.4])}
    np.testing.assert_allclose(wnd.setup(df, {'surface_blend': 'surface_effect'}, None, False, surface)['blend'],
                               [1., 0.4])
    for bad, msg in [({'surface_blend': 1.5}, r'\[0, 1\]'), ({'terrain': 'winstral'}, 'not supported'),
                     ({'surface_blend': 'surface_effect'}, 'needs toposcale.surface_effect'),
                     ({'curvature': 1}, 'Unknown')]:
        with pytest.raises(ValueError, match=msg):
            wnd.setup(df, bad, None, False)


@pytest.fixture(scope='module')
def case():
    return syn.make_era5(start='2020-06-18', n_days=1)


def store(case, path, wind10=True):
    plev = case.plev.copy(deep=True)
    plev['z'] = plev.z * G
    surf = case.surf.rename({'z': 'z_surf'}).copy(deep=True)
    surf['z_surf'] = surf.z_surf * G
    if wind10:
        surf['u10'] = surf.t2m * 0 + 1.
        surf['v10'] = surf.t2m * 0 - 2.
    xr.merge([plev, surf]).astype('float32').to_zarr(path, mode='w', zarr_format=3)
    return path


def run(case, path, wd, name, wind):
    rows = [syn.make_point(case, name='001', elevation=2000.)]
    df = pd.DataFrame([vars(r) for r in rows])
    cd = tz.ClimateDownscaler(path, wd / 'down', df, syn.horizon_da(rows), None, syn.EPSG, case.start, case.end,
                              '1h', store_name=name, wind=wind)
    return quiet(cd.downscale).load().isel(point_name=0)


def test_downscaler_blends_with_the_10m_wind(case, tmp_path):
    path = store(case, tmp_path / 'w.zarr')
    ref = run(case, path, tmp_path, 'ref.zarr', None)
    full = run(case, path, tmp_path, 'full.zarr', {'blend': np.array([1.]), 'terrain': 'none'})
    half = run(case, path, tmp_path, 'half.zarr', {'blend': np.array([0.5]), 'terrain': 'none'})
    np.testing.assert_allclose(full.u, 1., atol=1e-5)
    np.testing.assert_allclose(full.v, -2., atol=1e-5)
    np.testing.assert_allclose(half.u, 0.5 * (ref.u + 1.), atol=1e-4)
    assert half.attrs['wind_surface_blend'] == '0.50 to 0.50' and ref.attrs['wind_terrain'] == 'none'
    with pytest.raises(ValueError, match='10 m wind'):
        run(case, store(case, tmp_path / 'no10.zarr', wind10=False), tmp_path, 'x.zarr',
            {'blend': np.array([1.]), 'terrain': 'none'})


def test_fetcher_adds_the_10m_wind_for_the_blend(tmp_path, monkeypatch):
    from munch import DefaultMunch
    from TopoPyScale import era5_store as es
    from TopoPyScale import fetch_era5 as fe
    seen = {}
    monkeypatch.setattr(fe, 'fetch_era5_to_zarr', lambda *a, **k: seen.update(k))
    config = DefaultMunch.fromDict({'project': {'start': '2020-01-30', 'end': '2020-02-02', 'climate': 'era5',
                                                'extent': {'latN': 46.6, 'latS': 46.1, 'lonW': 7.1, 'lonE': 7.6}},
                                    'climate': {'path': str(tmp_path), 'era5': {'timestep': '1h', 'plevels': [700]}},
                                    'toposcale': {'wind_downscaling': {'surface_blend': 0.5}}})
    with contextlib.redirect_stdout(io.StringIO()):
        fe.FetchERA5(config).go_fetch('all')
    assert seen['surf_variables'] == es.SURF_VARIABLES + [wnd.U10, wnd.V10]


# ------------------------------------------------------------------------------------------- Helbig et al. (2017)
def test_helbig_fine_factor():
    a, b, c, d, e = wnd.HELBIG_FINE
    assert wnd.helbig_fine(0., 0.) == pytest.approx(c)                     # flat open ground
    ridge, hollow = wnd.helbig_fine([-0.1, 0.1], 0.3)
    assert ridge > c / (1 + d * 0.3 ** e) > hollow
    np.testing.assert_allclose(ridge, (1 + a * 0.1 / (1 + a * 0.1 ** b)) * c / (1 + d * 0.3 ** e))
    assert wnd.helbig_fine(0., 1.5) < wnd.helbig_fine(0., 0.5)               # steep slopes slower
    assert wnd.helbig_fine(2., 0.) == 0.                                     # floored far beyond the fit


def test_helbig_terrain_of_bowl_plane_and_fine_dem():
    x = np.arange(-600., 601., 10.)
    xx, yy = np.meshgrid(x, -x)
    lap, g2, h = wnd.helbig_terrain(2e-4 * (xx ** 2 + yy ** 2), 10.)
    # 30 m over a 10 m DEM; the Laplacian 4 A of the bowl times h / 4
    assert h == 30. and np.allclose(lap[5:-5, 5:-5], 2e-4 * 30.)
    lap, g2, h = wnd.helbig_terrain(0.3 * xx + 0.4 * yy, 10.)
    np.testing.assert_allclose(lap[5:-5, 5:-5], 0., atol=1e-12)
    np.testing.assert_allclose(g2[5:-5, 5:-5], 0.25)
    assert wnd.helbig_terrain(xx, 90.)[2] == 90.
    z = 0.3 * xx
    z[0, 0] = np.nan
    assert np.isnan(wnd.helbig_terrain(z, 10.)[0][0, 0])


def test_setup_helbig(caplog):
    df = pd.DataFrame({'point_name': ['top', 'foot'], 'x': [1500., 300.], 'y': [1500., 300.],
                       'slope': [0., 0.], 'aspect': [0., 0.]})
    cfg = {'terrain': 'helbig', 'surface_blend': 1}
    out = wnd.setup(df, cfg, dem_param(), per_cluster=False)
    np.testing.assert_allclose(out['blend'], 1.)
    assert out['fine'][0] > wnd.HELBIG_FINE[2] > out['fine'][1] > 0.95    # hilltop faster; foot: almost flat
    assert {'wind_fine', 'wind_laplacian', 'wind_mu'} <= set(df.columns) and df.wind_laplacian[0] < 0
    clusters = wnd.setup(df.copy(), cfg, dem_param(['top', 'foot']), per_cluster=True)
    assert clusters['fine'][0] < out['fine'][0]
    with pytest.raises(ValueError, match='needs the DEM parameters'):
        wnd.setup(df, cfg, None, False)
    with pytest.raises(ValueError, match='set surface_blend'):
        wnd.setup(df, {'terrain': 'helbig'}, dem_param(), False)
    coarse = dem_param().coarsen(x=3, y=3, boundary='trim').mean()
    with caplog.at_level('WARNING'):
        wnd.setup(df.copy(), cfg, coarse, False)
    assert 'fitted on 30 m cells' in caplog.text


def test_downscaler_downscales_the_10m_wind(case, tmp_path):
    path = store(case, tmp_path / 'w.zarr')
    ref = run(case, path, tmp_path, 'ref.zarr', None)
    out = run(case, path, tmp_path, 'helbig.zarr', {'terrain': 'helbig', 'blend': np.array([1.]),
                                                    'fine': np.array([1.3])})
    np.testing.assert_allclose(out.u, 1.3, rtol=1e-5)
    np.testing.assert_allclose(out.v, -2.6, rtol=1e-5)
    assert out.attrs['wind_terrain'] == 'helbig'
    # with a partial blend, the pressure-level wind is kept as it is
    out = run(case, path, tmp_path, 'half.zarr', {'terrain': 'helbig', 'blend': np.array([0.5]),
                                                  'fine': np.array([1.3])})
    np.testing.assert_allclose(out.u, 0.5 * ref.u + 0.5 * 1.3, rtol=1e-4, atol=1e-5)
    np.testing.assert_allclose(out.v, 0.5 * ref.v - 0.5 * 2.6, rtol=1e-4, atol=1e-5)


def test_a_project_switched_to_helbig_scales_its_10m_wind(case, tmp_path):
    from TopoPyScale.topoclass import Topoclass
    cfg = syn.write_project(case, tmp_path)
    for f in (tmp_path / 'inputs' / 'climate' / 'yearly').glob('SURF_*.nc'):
        with xr.open_dataset(f) as ds:
            ds = ds.load()
        ds['u10'], ds['v10'] = ds.t2m * 0 + 1., ds.t2m * 0 - 2.
        ds.to_netcdf(f)
    store_path = tmp_path / 'outputs' / 'downscaled' / 'down.zarr'
    over = {'outputs.variables': ['ws'], 'toposcale.wind_downscaling.surface_blend': 1}
    quiet(quiet(Topoclass, cfg, overrides=over).run, until='downscaling')
    with xr.open_zarr(store_path) as ds:
        np.testing.assert_allclose(ds.ws, np.sqrt(5.), rtol=1e-5)
    mp = quiet(Topoclass, cfg, overrides={**over, 'toposcale.wind_downscaling.terrain': 'helbig'})
    assert mp.status().loc['downscaling', 'state'] != 'up to date'
    quiet(mp.run, until='downscaling')
    df = pd.read_pickle(tmp_path / 'outputs' / 'df_centroids.pck').set_index('point_name')
    with xr.open_zarr(store_path) as ds:
        assert ds.attrs['wind_terrain'] == 'helbig'
        fine = df.wind_fine.to_xarray().sel(point_name=ds.point_name)
        np.testing.assert_allclose(ds.ws.load(), np.sqrt(5.) * fine.broadcast_like(ds.ws), rtol=1e-5)
    assert np.all(df.wind_fine > 0) and np.ptp(df.wind_fine) > 0.01


# ------------------------------------------------------------------------------------------- DEM read by blocks
def rough_dem(nan=True):
    rng = np.random.default_rng(1)
    x = np.arange(0., 2400., 30.)
    y = np.arange(1800., -1., -30.)
    xx, yy = np.meshgrid(x, y)
    z = 1500 + 300 * np.sin(xx / 500.) * np.cos(yy / 700.) + rng.normal(0, 3, xx.shape)
    if nan:
        z[5:9, 10:14] = np.nan
        z[0, :3] = np.nan
    labels = np.array(['a', 'b', 'c', 'd'])[((xx // 700) + 2 * (yy // 1000)).astype(int) % 4]
    ds = xr.Dataset({'elevation': (('y', 'x'), z), 'point_name': (('y', 'x'), labels)}, coords={'x': x, 'y': y})
    gy, gx = np.gradient(np.where(np.isfinite(z), z, 1500.), 30.)
    ds['slope'] = (('y', 'x'), np.where(np.isfinite(z), np.arctan(np.hypot(gx, gy)), np.nan))
    return ds


@pytest.mark.parametrize('block_cells', [50, 700, 10 ** 7])
def test_blocks_give_the_values_of_the_whole_grid(block_cells):
    ds = rough_dem()
    z = ds.elevation.values
    names = ['a', 'b', 'c', 'd']
    clusters = pd.DataFrame({'point_name': names, 'x': 0., 'y': 0.})
    rng = np.random.default_rng(2)
    points = pd.DataFrame({'point_name': [f'p{i}' for i in range(30)], 'x': rng.uniform(-20, 2420, 30),
                           'y': rng.uniform(-20, 1820, 30)})
    points.loc[0, ['x', 'y']] = [330., 1650.]       # a no-data cell
    labels = pd.Series(ds.point_name.values.ravel())

    def whole(c):
        means = pd.Series(c.ravel()).groupby(labels).mean().reindex(names).values
        iy = np.abs(ds.y.values[:, None] - points.y.values[None, :]).argmin(axis=0)
        ix = np.abs(ds.x.values[:, None] - points.x.values[None, :]).argmin(axis=0)
        return means, c[iy, ix]

    n = 17
    ref_c = wnd.curvature(z, 30., 500.)
    for per, df, ref in [(True, clusters, whole(ref_c)[0]), (False, points, whole(ref_c)[1])]:
        values, largest = wnd.terrain_at_points(ds, df, per, n, lambda p: {'c': wnd._curvature_kernel(p, n, n * 30.)},
                                                block_cells=block_cells)
        np.testing.assert_allclose(values['c'], ref, rtol=1e-12, atol=1e-15)
        assert largest['c'] == pytest.approx(np.nanmax(np.abs(ref_c)), rel=1e-12)
    lap, g2, h = wnd.helbig_terrain(z, 30.)
    for per, df, pick in [(True, clusters, 0), (False, points, 1)]:
        values, _ = wnd.terrain_at_points(ds, df, per, 1,
                                          lambda p: dict(zip(('lap', 'g2'), wnd._helbig_kernel(p, 1, 30.))),
                                          block_cells=block_cells)
        np.testing.assert_allclose(values['lap'], whole(lap)[pick], rtol=1e-12, atol=1e-15)
        np.testing.assert_allclose(values['g2'], whole(g2)[pick], rtol=1e-12, atol=1e-15)
    assert np.isnan(wnd.terrain_at_points(ds, points, False, 1, lambda p: {'z': p[1:-1, 1:-1]})[0]['z'][0])
    assert wnd._blockwise_nan(ds.slope, 'max') == pytest.approx(float(np.nanmax(ds.slope.values)))


def test_setup_reads_the_dem_by_blocks(monkeypatch):
    ds = rough_dem()
    df = pd.DataFrame({'point_name': ['a', 'b', 'c', 'd'], 'x': 0., 'y': 0., 'slope': 0., 'aspect': 0.})
    full = {t: wnd.setup(df.copy(), {'terrain': t, 'surface_blend': 1}, ds, True) for t in ('liston_elder', 'helbig')}
    monkeypatch.setattr(wnd, 'BLOCK_CELLS', 100)
    for t, key in [('liston_elder', 'curvature'), ('helbig', 'fine')]:
        np.testing.assert_allclose(wnd.setup(df.copy(), {'terrain': t, 'surface_blend': 1}, ds, True)[key],
                                   full[t][key], rtol=1e-12)
    # the whole-grid functions and the setup agree
    c = wnd.curvature(ds.elevation.values, 30., 500.)
    means = pd.Series(c.ravel()).groupby(ds.point_name.values.ravel()).mean().reindex(df.point_name).values
    np.testing.assert_allclose(full['liston_elder']['curvature'], means / (2 * np.nanmax(np.abs(c))), rtol=1e-12)


def test_nearest_index_is_argmin():
    rng = np.random.default_rng(3)
    for coords in [np.arange(0., 300., 30.), np.arange(270., -1., -30.), np.array([5.])]:
        values = np.r_[rng.uniform(-50, 350, 200), coords + 15., coords]
        np.testing.assert_array_equal(wnd.nearest_index(coords, values),
                                      np.abs(coords[:, None] - values[None, :]).argmin(axis=0))


def test_clusters_matched_by_index_or_by_name():
    ds = rough_dem()
    names = np.array(['a', 'b', 'c', 'd'])
    ind = (ds.point_name == 'b') * 1 + (ds.point_name == 'c') * 2 + (ds.point_name == 'd') * 3
    ds['point_ind'] = ind.where(ds.point_name != 'a', 7)               # cluster a has index 7
    df = pd.DataFrame({'point_name': names, 'point_ind': [7, 1, 2, 3], 'x': 0., 'y': 0.})
    by_name = wnd._cluster_codes(ds.drop_vars('point_ind'), df)(slice(None))
    np.testing.assert_array_equal(wnd._cluster_codes(ds, df)(slice(None)), by_name)
    # the index is used when it matches the names; a stale index (another numbering) falls back to the names
    kernel = lambda p: {'z': p[17:-17, 17:-17]}      # noqa: E731
    ref, _ = wnd.terrain_at_points(ds.drop_vars('point_ind'), df, True, 17, kernel, block_cells=200)
    for d in (ds, ds.assign(point_ind=(ds.point_ind + 1) % 8)):
        out, _ = wnd.terrain_at_points(d, df, True, 17, kernel, block_cells=200)
        np.testing.assert_allclose(out['z'], ref['z'], rtol=1e-12)
    codes = wnd._cluster_codes(ds.assign(point_ind=(ds.point_ind + 1) % 8), df)
    assert codes.__name__ == 'by_name' and wnd._cluster_codes(ds, df).__name__ == 'by_index'
    masked = ds.assign(point_ind=ds.point_ind.where(ds.point_name != 'd', -9999),
                       point_name=ds.point_name.where(ds.point_name != 'd', '-9999'))
    code = wnd._cluster_codes(masked, df)(slice(None))
    assert wnd._cluster_codes(masked, df).__name__ == 'by_index' and (code == -1).sum() == (ds.point_name == 'd').sum()
    # indices far from 0..n-1: matched without a lookup table
    far = ds.assign(point_ind=ds.point_ind + 10 ** 9)
    far_df = df.assign(point_ind=df.point_ind + 10 ** 9)
    assert wnd._cluster_codes(far, far_df).__name__ == 'by_index'
    np.testing.assert_array_equal(wnd._cluster_codes(far, far_df)(slice(None)), by_name)
