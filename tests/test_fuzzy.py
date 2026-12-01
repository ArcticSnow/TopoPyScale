"""
Fuzzy mapping of the clusters onto the DEM (sampling.toposub.mapping: fuzzy, topo_sub.fuzzy_memberships,
Topoclass.memberships and to_grid): weights, groups, reuse, and the maps of the report.
"""
import contextlib
import io
import json
import re

import numpy as np
import pandas as pd
import pytest
import xarray as xr

import synthetic_era5 as syn
from TopoPyScale import config_schema as cs
from TopoPyScale import log
from TopoPyScale import topo_sub as ts

FEATURES = {'x': 1, 'y': 1, 'elevation': 1}


def quiet(fun, *args, **kwargs):
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        return fun(*args, **kwargs)


def small(groups=False):
    """A 6 x 9 grid in three clusters of three columns (two groups: the first cluster, the others), one cell masked."""
    x, y = np.arange(9.) * 10, np.arange(6.)[::-1] * 10
    X, Y = np.meshgrid(x, y)
    elev = 1000 + 5 * X
    label = (X // 30).astype(int)
    label[0, 0] = -9999
    ds = xr.Dataset({'elevation': (('y', 'x'), elev), 'point_ind': (('y', 'x'), label)}, coords={'x': x, 'y': y})
    if groups:
        ds['cluster_group'] = (('y', 'x'), np.where(label == 0, 1, 2))
    cells = pd.DataFrame({'x': X.ravel(), 'y': Y.ravel(), 'elevation': elev.ravel(), 'p': label.ravel()})
    cen = cells[cells.p >= 0].groupby('p')[list(FEATURES)].mean().reset_index().rename(columns={'p': 'point_ind'})
    return ds, cen


def test_weights_nearest_first_summing_to_one():
    ds, cen = small()
    ind, w = ts.fuzzy_memberships(ds, cen, FEATURES, exponent=1.4, neighbours=3)
    assert ind.shape == (6, 9, 3) and ind[0, 0, 0] == -1 and w[0, 0].sum() == 0
    ok = ind[..., 0] >= 0
    np.testing.assert_allclose(w.sum(-1)[ok], 1, atol=1e-6)
    assert (np.diff(w[ok], axis=-1) <= 1e-7).all()                       # nearest first
    # a cell's nearest cluster is its own in this layout
    assert (ind[..., 0][ok] == ds.point_ind.values[ok]).all()
    # a larger exponent shares the weight more
    _, w2 = ts.fuzzy_memberships(ds, cen, FEATURES, exponent=2.5, neighbours=3)
    assert w2[..., 0][ok].mean() < w[..., 0][ok].mean()
    with pytest.raises(ValueError, match='above 1'):
        ts.fuzzy_memberships(ds, cen, FEATURES, exponent=1)


def test_cell_on_a_centroid_and_groups():
    ds, cen = small()
    # move the centroid of cluster 1 on a cell: that cell is all in it
    cell = ds.isel(y=2, x=4)
    cen.loc[cen.point_ind == 1, ['x', 'y', 'elevation']] = [float(cell.x), float(cell.y), float(cell.elevation)]
    ind, w = ts.fuzzy_memberships(ds, cen, FEATURES, neighbours=3)
    assert ind[2, 4, 0] == 1 and w[2, 4, 0] > 0.999
    # with groups, the cells of group 1 (cluster 0) have no other neighbour
    ds, cen = small(groups=True)
    ind, w = ts.fuzzy_memberships(ds, cen, FEATURES, neighbours=3)
    g1 = ds.cluster_group.values == 1
    assert (ind[g1 & (ds.point_ind.values >= 0)][:, 0] == 0).all() and (ind[g1][:, 1:] == -1).all()
    assert set(np.unique(ind[~g1 & (ds.point_ind.values >= 0)][:, :2])) == {1, 2}


@pytest.fixture(autouse=True)
def restore_logging():
    # the projects are quiet (project.verbose: False sets the TopoPyScale logger); give the next tests the defaults
    yield
    log.setup()


@pytest.fixture(scope='module')
def case():
    return syn.make_era5(start='2020-06-18', n_days=2)


@pytest.fixture
def project(case, tmp_path):
    cfg = syn.write_project(case, tmp_path, n_clusters=6)
    cfg['sampling']['toposub']['mapping'] = 'fuzzy'
    return tmp_path, cfg


def new(cfg, **overrides):
    from TopoPyScale.topoclass import Topoclass
    return quiet(Topoclass, cfg, overrides=overrides or None)


def test_memberships_follow_the_clusters_and_change_nothing_else(project):
    root, cfg = project
    mp = new(cfg)
    quiet(mp.run, until='sampling')
    fname = root / 'outputs' / 'memberships.nc'
    assert fname.is_file()
    points = root / 'outputs' / 'df_centroids.pck'
    stamp = points.stat().st_mtime_ns, fname.stat().st_mtime_ns
    m = quiet(mp.memberships)
    assert m.member_ind.shape[-1] == 8 and fname.stat().st_mtime_ns == stamp[1]      # reused
    # another exponent: the memberships again, not the clusters
    mp = new(cfg, **{'sampling.toposub.fuzzy_exponent': 2.0})
    assert quiet(mp.status).loc['sampling', 'state'] == 'up to date'
    m2 = quiet(mp.memberships)
    assert points.stat().st_mtime_ns == stamp[0] and fname.stat().st_mtime_ns != stamp[1]
    clustered = m.member_ind.values[..., 0] >= 0
    assert m2.member_weight.values[..., 0][clustered].mean() < m.member_weight.values[..., 0][clustered].mean()


def test_to_grid(project):
    root, cfg = project
    mp = new(cfg)
    quiet(mp.run, until='downscaling')
    pts = mp.points
    elev = pd.Series(pts.elevation.values, index=pts.point_name.astype(str))
    crisp = quiet(mp.to_grid, elev, mapping='crisp')
    fuzzy = quiet(mp.to_grid, elev)
    assert crisp.dims == fuzzy.dims == ('y', 'x') and fuzzy.attrs['mapping'] == 'fuzzy'
    # crisp: each cell takes its cluster
    ind = mp.terrain.point_ind.values
    by_ind = dict(zip(pts.point_ind.astype(int), pts.elevation))
    np.testing.assert_allclose(crisp.values[ind >= 0], [by_ind[i] for i in ind[ind >= 0]])
    # fuzzy: the weighted mean of the nearest clusters, within the range of the clusters, smoother
    m = quiet(mp.memberships)
    i, j = np.argwhere(ind >= 0)[5]
    expect = sum(w * by_ind[int(p)] for p, w in zip(m.member_ind.values[i, j], m.member_weight.values[i, j]) if p >= 0)
    assert np.isclose(fuzzy.values[i, j], expect, rtol=1e-5)
    v = fuzzy.values[ind >= 0]
    assert v.min() >= pts.elevation.min() - 1e-6 and v.max() <= pts.elevation.max() + 1e-6
    jump = lambda g: np.nanmean(np.abs(np.diff(g.values, axis=1)))           # noqa: E731
    assert jump(fuzzy) < jump(crisp)
    # a variable of the store over two time steps, and the period mean by name
    two = quiet(mp.to_grid, mp.downscaled.t.isel(time=[0, 5]))
    assert two.dims == ('time', 'y', 'x') and two.sizes['time'] == 2
    np.testing.assert_allclose(quiet(mp.to_grid, 't').values, quiet(mp.to_grid, mp.downscaled.t.mean('time')).values)
    # the report draws the fuzzy cells, with areas from the weights
    data = json.loads(re.search(r'id="data">(.*?)</script>', quiet(mp.report).read_text(encoding='utf-8'),
                                re.S).group(1))
    assert data['map']['fuzzy']['k'] == 4 and abs(sum(data['points']['area']) - 100) < 0.01     # rounded to 3 digits


def test_points_have_no_grid(project, case):
    root, cfg = project
    pd.DataFrame({'name': ['a'], 'x': [case.x0], 'y': [case.y0]}).to_csv(root / 'inputs' / 'dem' / 'p.csv',
                                                                          index=False)
    cfg['sampling'] = {'method': 'points', 'points': {'csv_file': 'p.csv', 'name_column': 'name'}}
    mp = new(cfg)
    with pytest.raises(ValueError, match='toposub'):
        mp.to_grid(pd.Series([1.], index=['a']))


def test_config():
    base = {'project': {'start': '2020-01-01', 'end': '2020-01-02'}, 'dem': {'file': 'd.tif', 'epsg': 32632},
            'sampling': {'toposub': {'n_clusters': 5}}}
    for bad in [{'mapping': 'soft'}, {'fuzzy_exponent': 1}, {'fuzzy_neighbours': 0}]:
        cfg = json.loads(json.dumps(base))
        cfg['sampling']['toposub'].update(bad)
        with pytest.raises(cs.ConfigError):
            cs.load_config(cfg)
    cfg, _ = cs.load_config(base)
    assert cfg.sampling.toposub.mapping == 'crisp' and cfg.sampling.toposub.fuzzy_exponent == 1.4
