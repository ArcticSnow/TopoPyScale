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


@pytest.fixture(scope='module')
def case():
    return syn.make_era5(start='2020-06-18', n_days=2)


@pytest.fixture
def project(case, tmp_path):
    return tmp_path, syn.write_project(case, tmp_path)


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


def test_a_shorter_period_keeps_the_store(project, case):
    """A shorter period is a part of the store: nothing is computed (see test_incremental for a longer one)."""
    root, cfg = project
    mp = new(cfg)
    run(mp)
    before = mtimes(root)
    mp.update({'project.end': case.start})
    assert set(states(mp).values()) == {'up to date'}
    run(mp)
    assert mtimes(root) == before
    assert mp.downscaled.sizes['time'] == 24


def test_options_that_do_not_change_results_keep_the_outputs(project):
    root, cfg = project
    run(new(cfg))
    mp = new(cfg, **{'toposcale.point_block': 2, 'project.cpu_cores': 2})
    assert states(mp)['downscaling'] == 'up to date'


def test_a_new_dem_recomputes_everything(project, case):
    root, cfg = project
    run(new(cfg))
    syn.write_dem(root / 'inputs' / 'dem' / 'dem.tif', case.x0, case.y0, bump=20.)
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


def test_climate_layout_ignores_the_time_steps(case, tmp_path):
    from TopoPyScale import fetch_era5 as fe
    syn.write_era5_netcdf(case, tmp_path / 'nc', n_parts=1)
    quiet(fe.netcdf_to_zarr, tmp_path / 'nc', tmp_path / 'ERA5.zarr')
    short = syn.make_era5(start=case.start, n_days=1)
    syn.write_era5_netcdf(short, tmp_path / 'nc1', n_parts=1)
    quiet(fe.netcdf_to_zarr, tmp_path / 'nc1', tmp_path / 'short.zarr')
    assert pv.climate_layout(tmp_path / 'ERA5.zarr') == pv.climate_layout(tmp_path / 'short.zarr')
    assert pv.climate_layout(tmp_path / 'missing.zarr') is None
    coarse = syn.make_era5(start=case.start, n_days=1, d=0.5)
    syn.write_era5_netcdf(coarse, tmp_path / 'nc2', n_parts=1)
    quiet(fe.netcdf_to_zarr, tmp_path / 'nc2', tmp_path / 'coarse.zarr')
    assert pv.climate_layout(tmp_path / 'coarse.zarr') != pv.climate_layout(tmp_path / 'short.zarr')


def test_time_steps_encoding():
    done = np.array([0, 1, 1, 1, 0, 1, 1], bool)
    stamps = np.array([0, 5, 5, 7, 0, 7, 7], 'uint64')
    runs = pv.encode_steps(done, stamps)
    assert runs == [[1, 3, 5], [3, 4, 7], [5, 7, 7]]
    d, st = pv.decode_steps(runs, 9)
    assert (d[:7] == done).all() and not d[7:].any() and (st[:7] == stamps).all()
    assert pv.ranges([0, 1, 1, 0, 1]) == [(1, 3), (4, 5)]
