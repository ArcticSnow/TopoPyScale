"""
Provenance of the outputs: a step reuses its output when nothing it was made from changed, recomputes it otherwise,
and the steps after it follow.
"""
import contextlib
import io
import json

import numpy as np
import pandas as pd
import pytest
import xarray as xr

import synthetic_era5 as syn
from TopoPyScale import config_schema
from TopoPyScale import provenance as pv

rasterio = pytest.importorskip('rasterio')
pytest.importorskip('sklearn')


def quiet(fun, *args, **kwargs):
    with contextlib.redirect_stdout(io.StringIO()):
        return fun(*args, **kwargs)


def write_dem(path, x0, y0, bump=0.):
    from rasterio.transform import from_origin
    ny, nx, dx = 24, 30, 50.
    i, j = np.mgrid[0:ny, 0:nx]
    dem = 1500 + 300 * np.exp(-((i - 10) ** 2 + (j - 18) ** 2) / 60.) + 4 * np.sin(j / 3.) + bump * (i > 12)
    with rasterio.open(path, 'w', driver='GTiff', height=ny, width=nx, count=1, dtype='float32',
                       crs=f'EPSG:{syn.EPSG}', transform=from_origin(x0 - nx * dx / 2, y0 + ny * dx / 2, dx, dx)) as d:
        d.write(dem.astype('float32'), 1)


@pytest.fixture(scope='module')
def case():
    return syn.make_era5(start='2020-06-18', n_days=2)


@pytest.fixture
def project(case, tmp_path):
    (tmp_path / 'inputs' / 'dem').mkdir(parents=True)
    write_dem(tmp_path / 'inputs' / 'dem' / 'dem.tif', case.x0, case.y0)
    syn.write_era5_netcdf(case, tmp_path / 'inputs' / 'climate' / 'yearly', n_parts=1)
    cfg = {'project': {'directory': str(tmp_path), 'start': case.start, 'end': case.end, 'climate': 'era5',
                       'verbose': False, 'log_file': False},
           'climate': {'era5': {'plevels': [700, 850, 1000]}},
           'dem': {'file': 'dem.tif', 'epsg': syn.EPSG, 'horizon_increments': 45},
           'sampling': {'toposub': {'n_clusters': 4, 'clustering_method': 'kmean'}}}
    return tmp_path, cfg


def new(cfg, **overrides):
    from TopoPyScale.topoclass import Topoclass
    return quiet(Topoclass, cfg, overrides=overrides or None)


def run(mp):
    for step in [mp.compute_dem_param, mp.extract_topo_param, mp.compute_horizon, mp.downscale_climate]:
        quiet(step)


def mtimes(root):
    files = {'dem_param': 'outputs/ds_param.nc', 'horizons': 'outputs/da_horizon.nc',
             'downscaling': 'outputs/downscaled/down.zarr/zarr.json'}
    return {k: (root / f).stat().st_mtime_ns for k, f in files.items()}


def states(mp):
    return dict(mp.status().state)


def test_a_rerun_reuses_every_output(project):
    root, cfg = project
    mp = new(cfg)
    assert set(states(mp).values()) == {'missing'}
    run(mp)
    assert set(states(mp).values()) == {'up to date'}
    before, points = mtimes(root), mp.toposub.df_centroids.point_name.tolist()

    again = new(cfg)
    assert set(states(again).values()) == {'up to date'}
    run(again)
    assert mtimes(root) == before
    assert again.toposub.df_centroids.point_name.tolist() == points
    assert again.downscaled_pts.sizes['point_name'] == len(points)


def test_a_change_recomputes_its_step_and_the_steps_after_it(project):
    root, cfg = project
    mp = new(cfg)
    run(mp)
    before = mtimes(root)
    mp.update(sampling={'toposub': {'n_clusters': 3}})
    st = mp.status()
    assert st.state.to_dict() == {'dem_param': 'up to date', 'sampling': 'out of date', 'horizons': 'out of date',
                                  'downscaling': 'out of date'}
    assert 'toposub.n_clusters: 4 -> 3' in st.loc['sampling', 'changes']
    assert st.loc['horizons', 'changes'] == 'follows sampling'
    run(mp)
    after = mtimes(root)
    # ds_param.nc is rewritten with the new cluster map, its DEM parameters are kept
    assert after['horizons'] != before['horizons'] and after['downscaling'] != before['downscaling']
    assert len(mp.toposub.df_centroids) == 3 and mp.downscaled_pts.sizes['point_name'] == 3
    with xr.open_dataset(root / 'outputs' / 'ds_param.nc', engine='h5netcdf') as ds:
        assert np.unique(ds.cluster_labels.values).size == 3
    assert set(states(mp).values()) == {'up to date'}


def test_a_new_period_only_recomputes_the_downscaling(project, case):
    root, cfg = project
    mp = new(cfg)
    run(mp)
    before = mtimes(root)
    mp.update({'project.end': case.start})
    st = mp.status()
    assert st.state.to_dict() == {'dem_param': 'up to date', 'sampling': 'up to date', 'horizons': 'up to date',
                                  'downscaling': 'out of date'}
    assert st.loc['downscaling', 'changes'].startswith('end:')
    run(mp)
    after = mtimes(root)
    assert after['dem_param'] == before['dem_param'] and after['horizons'] == before['horizons']
    assert mp.downscaled_pts.sizes['time'] == 24


def test_options_that_do_not_change_results_keep_the_outputs(project):
    root, cfg = project
    run(new(cfg))
    mp = new(cfg, **{'toposcale.point_block': 2, 'project.cpu_cores': 2})
    assert states(mp)['downscaling'] == 'up to date'


def test_a_new_dem_recomputes_everything(project, case):
    root, cfg = project
    run(new(cfg))
    write_dem(root / 'inputs' / 'dem' / 'dem.tif', case.x0, case.y0, bump=20.)
    st = new(cfg).status()
    assert st.loc['dem_param', 'changes'] == 'input dem changed'
    assert (st.state == 'out of date').all()


def strip_provenance(root):
    f = root / 'outputs' / 'ds_param.nc'
    with xr.open_dataset(f, engine='h5netcdf') as ds:
        ds = ds.load()
    del ds.attrs[pv.ATTR]
    ds.to_netcdf(f, engine='h5netcdf')
    f = root / 'outputs' / 'df_centroids.pck'
    df = pd.read_pickle(f)
    df.attrs = {}
    df.to_pickle(f)
    f = root / 'outputs' / 'da_horizon.nc'
    with xr.open_dataarray(f, engine='h5netcdf') as da:
        da = da.load()
    del da.attrs[pv.ATTR]
    da.to_netcdf(f, engine='h5netcdf')
    import zarr
    g = zarr.open_group(str(root / 'outputs' / 'downscaled' / 'down.zarr'), mode='a', use_consolidated=False)
    del g.attrs[pv.ATTR]


def test_outputs_of_earlier_versions_are_reused_except_the_downscaled_points(project):
    root, cfg = project
    run(new(cfg))
    strip_provenance(root)
    mp = new(cfg)
    assert set(states(mp).values()) == {'earlier version'}
    before = mtimes(root)
    run(mp)
    after = mtimes(root)
    assert after['dem_param'] == before['dem_param'] and after['horizons'] == before['horizons']
    assert after['downscaling'] != before['downscaling']
    assert states(mp)['downscaling'] == 'up to date'


def test_horizons_of_an_earlier_version_for_other_points_are_recomputed(project):
    root, cfg = project
    mp = new(cfg)
    run(mp)
    strip_provenance(root)
    f = root / 'outputs' / 'da_horizon.nc'
    with xr.open_dataarray(f, engine='h5netcdf') as da:
        da = da.load()
    da['x'] = da.x + 100.
    da.to_netcdf(f, engine='h5netcdf')
    mp = new(cfg)
    quiet(mp.compute_dem_param), quiet(mp.extract_topo_param), quiet(mp.compute_horizon)
    assert pv.ATTR in mp.da_horizon.attrs


def test_downscaled_store_with_its_record_opens_consolidated(project):
    root, cfg = project
    run(new(cfg))
    store = root / 'outputs' / 'downscaled' / 'down.zarr'
    with xr.open_zarr(str(store), consolidated=True) as ds:
        assert json.loads(ds.attrs[pv.ATTR])['step'] == 'downscaling'


def test_flat_overrides():
    assert config_schema.flat_overrides({'sampling': {'toposub': {'n_clusters': 3}}, 'project.cpu_cores': 2}) == \
        {'sampling.toposub.n_clusters': 3, 'project.parallelization.setting.multicore.CPU_cores': 2}
    feats = {'elevation': 2, 'svf': 1}
    assert config_schema.flat_overrides({'sampling': {'toposub': {'clustering_features': feats}}}) == \
        {'sampling.toposub.clustering_features': feats}


def test_changes_lists_what_differs():
    old = pv.record('sampling', {'method': 'toposub', 'toposub': {'n_clusters': 4}}, {'dem_param': 'a', 'mask': 'm'})
    new_ = pv.record('sampling', {'method': 'toposub', 'toposub': {'n_clusters': 6}}, {'dem_param': 'b', 'groups': 'g'})
    assert pv.changes(old, old) == []
    assert pv.changes(None, new_) is None
    assert pv.changes(old, new_) == ['toposub.n_clusters: 4 -> 6', 'input dem_param changed', 'input groups added',
                                     'input mask removed']
    old['version'] = 0
    assert pv.changes(old, old | {'version': 1})[0] == 'sampling computation changed (version 0 -> 1)'


def test_climate_signature_ignores_time_steps_outside_the_period(case, tmp_path):
    from TopoPyScale import fetch_era5 as fe
    syn.write_era5_netcdf(case, tmp_path / 'nc', n_parts=1)
    quiet(fe.netcdf_to_zarr, tmp_path / 'nc', tmp_path / 'ERA5.zarr')
    t0 = case.start
    t1 = str((pd.Timestamp(case.start) + pd.Timedelta('1D')).date())
    first_day = pv.climate_signature(tmp_path / 'ERA5.zarr', t0, t0)
    assert first_day == pv.climate_signature(tmp_path / 'ERA5.zarr', t0, t0)
    assert first_day != pv.climate_signature(tmp_path / 'ERA5.zarr', t0, t1)
    assert pv.climate_signature(tmp_path / 'missing.zarr', t0, t1) is None
