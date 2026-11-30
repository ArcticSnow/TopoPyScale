"""
Extra layers of the DEM stack (dem.layers, dem_layers.py): put on the DEM grid from another projection and
resolution, used by the clustering (groups, features), carried to the points, and redone alone when they change.
"""
import contextlib
import io
import json
import os
import re

import numpy as np
import pandas as pd
import pytest

import synthetic_era5 as syn
from TopoPyScale import config_schema as cs
from TopoPyScale import dem_layers as dl

rasterio = pytest.importorskip('rasterio')
pytest.importorskip('sklearn')
from rasterio.transform import from_origin  # noqa: E402

CLASSES = {10: 'forest', 30: 'grass', 80: 'water'}


def quiet(fun, *args, **kwargs):
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        return fun(*args, **kwargs)


@pytest.fixture(scope='module')
def case():
    return syn.make_era5(start='2020-06-18', n_days=2)


def lonlat_box(case, half_x=900, half_y=700):
    from pyproj import Transformer
    t = Transformer.from_crs(syn.EPSG, 4326, always_xy=True)
    w, s = t.transform(case.x0 - half_x, case.y0 - half_y)
    e, n = t.transform(case.x0 + half_x, case.y0 + half_y)
    return w, s, e, n


def write_landcover(path, case, swap=False):
    """Three classes in thirds of longitude, in EPSG:4326 (a nodata band outside the DEM)."""
    w, s, e, n = lonlat_box(case)
    nx, ny = 90, 60
    third = np.arange(nx) * 3 // nx
    codes = np.array([80, 30, 10] if swap else [10, 30, 80])[third]
    data = np.tile(codes, (ny, 1)).astype('uint8')
    data[:2] = 255
    with rasterio.open(path, 'w', driver='GTiff', height=ny, width=nx, count=1, dtype='uint8', crs='EPSG:4326',
                       transform=from_origin(w, n, (e - w) / nx, (n - s) / ny), nodata=255) as d:
        d.write(data, 1)
    return w, e


def write_canopy(path, case, factor=1., hole=False):
    """Canopy height on 200 m cells of the DEM projection, 3 m per row southwards (nodata in the west if hole)."""
    data = (np.arange(7)[::-1, None] * 3. * factor + 0 * np.arange(9)[None]).astype('float32')
    if hole:
        data[:, :3] = -9999
    with rasterio.open(path, 'w', driver='GTiff', height=7, width=9, count=1, dtype='float32',
                       crs=f'EPSG:{syn.EPSG}', transform=from_origin(case.x0 - 900, case.y0 + 700, 200, 200),
                       nodata=-9999) as d:
        d.write(data, 1)


@pytest.fixture
def project(case, tmp_path):
    cfg = syn.write_project(case, tmp_path, n_clusters=6)
    write_landcover(tmp_path / 'inputs' / 'dem' / 'lc.tif', case)
    write_canopy(tmp_path / 'inputs' / 'dem' / 'canopy.tif', case)
    cfg['dem']['layers'] = {'landcover': {'file': 'inputs/dem/lc.tif', 'kind': 'categorical', 'classes': CLASSES},
                            'canopy': {'file': 'canopy.tif', 'kind': 'continuous'}}      # found in inputs/dem/
    cfg['sampling']['toposub']['clustering_groups'] = 'landcover'
    return tmp_path, cfg


def new(cfg, **overrides):
    from TopoPyScale.topoclass import Topoclass
    return quiet(Topoclass, cfg, overrides=overrides or None)


def run(cfg, until='sampling', **overrides):
    mp = new(cfg, **overrides)
    quiet(mp.run, until=until)
    return mp


def test_layers_on_the_dem_grid_and_in_the_points(project, case):
    root, cfg = project
    mp = run(cfg)
    ds = mp.terrain
    lc = ds.landcover.transpose('y', 'x').values
    assert lc.dtype.kind == 'i' and set(np.unique(lc)) == {10, 30, 80}
    assert dl.classes(ds, 'landcover') == CLASSES
    # the class of each DEM cell is that of its centre in the lon/lat raster, but on the borders of the thirds
    from pyproj import Transformer
    w, _, e, _ = lonlat_box(case)
    X, Y = np.meshgrid(ds.x.values, ds.y.values)
    lon, _ = Transformer.from_crs(syn.EPSG, 4326, always_xy=True).transform(X, Y)
    expected = np.array([10, 30, 80])[np.clip(((lon - w) / (e - w) * 3).astype(int), 0, 2)]
    assert (lc == expected).mean() > 0.95
    # canopy: the 200 m cell holding each 50 m cell (average of one cell)
    canopy = ds.canopy.transpose('y', 'x').values
    row = ((case.y0 + 700 - Y) // 200).astype(int)
    assert np.isclose(canopy, (6 - row) * 3., atol=0.05).mean() > 0.95
    # the clusters never mix classes: majority share 100 %, a class per group
    pts = mp.points
    assert set(pts.landcover) == {10, 30, 80} and (pts.landcover_share == 100).all()
    labels = ds.point_ind.transpose('y', 'x').values
    for _, p in pts.iterrows():
        cells = lc[labels == p.point_ind]
        assert (cells == p.landcover).all()
        assert np.isclose(p.canopy, canopy[labels == p.point_ind].mean(), atol=1e-3)
    assert set(pts.attrs['layers']) == {'landcover', 'landcover_share', 'canopy'}


def test_a_layer_change_redoes_what_depends_on_it_only(project, case):
    root, cfg = project
    mp = run(cfg)
    param = root / 'outputs' / 'ds_param.nc'
    points = root / 'outputs' / 'df_centroids.pck'
    svf = mp.terrain.svf.values.copy()
    record = mp.points.attrs['topopyscale_provenance']
    stamps = param.stat().st_mtime_ns, points.stat().st_mtime_ns
    mp = run(cfg)
    assert (param.stat().st_mtime_ns, points.stat().st_mtime_ns) == stamps      # nothing changed: nothing written

    # canopy (not used by the clustering) doubled: the layer redone, not the svf; the points keep their clusters
    canopy = mp.points.canopy.values
    write_canopy(root / 'inputs' / 'dem' / 'canopy.tif', case, factor=2.)
    mp = new(cfg)
    assert quiet(mp.status).loc['sampling', 'state'] == 'up to date'
    quiet(mp.run, until='sampling')
    np.testing.assert_array_equal(mp.terrain.svf.values, svf)
    np.testing.assert_allclose(mp.points.canopy.values, 2 * canopy, rtol=1e-3, atol=0.05)
    assert mp.points.attrs['topopyscale_provenance'] == record

    # landcover (the groups of the clustering) changed: the points are computed again
    write_landcover(root / 'inputs' / 'dem' / 'lc.tif', case, swap=True)
    mp = new(cfg)
    assert quiet(mp.status).loc['sampling', 'state'] == 'out of date'
    quiet(mp.run, until='sampling')
    assert mp.points.attrs['topopyscale_provenance'] != record

    # canopy removed from the config: dropped from ds_param and the points
    del cfg['dem']['layers']['canopy']
    mp = run(cfg)
    assert 'canopy' not in mp.terrain and 'canopy' not in mp.points
    assert 'landcover' in mp.points


def test_continuous_layer_as_clustering_feature(project, case):
    root, cfg = project
    write_canopy(root / 'inputs' / 'dem' / 'canopy.tif', case, hole=True)
    cfg['sampling']['toposub']['clustering_groups'] = None
    cfg['sampling']['toposub']['clustering_features'] = {'x': 1, 'y': 1, 'elevation': 1, 'canopy': 2}
    mp = run(cfg)
    labels = mp.terrain.point_ind.transpose('y', 'x').values
    canopy = mp.terrain.canopy.transpose('y', 'x').values
    # the cells without canopy are not clustered
    assert (labels[np.isnan(canopy)] < 0).all() and (labels[~np.isnan(canopy)] >= 0).all()
    assert 'landcover_share' in mp.points       # still carried, as an attribute


def test_points_take_the_values_of_their_cell(project, case):
    root, cfg = project
    pts = pd.DataFrame({'name': ['a', 'b'], 'x': [case.x0 - 600, case.x0 + 600], 'y': [case.y0, case.y0]})
    pts.to_csv(root / 'inputs' / 'dem' / 'pts.csv', index=False)
    cfg['sampling'] = {'method': 'points', 'points': {'csv_file': 'pts.csv', 'name_column': 'name'}}
    mp = run(cfg)
    assert list(mp.points.landcover) == [10, 80]
    assert mp.points.landcover_share.isna().all()


def test_config_checks():
    base = {'project': {'start': '2020-01-01', 'end': '2020-01-02'}, 'dem': {'file': 'd.tif', 'epsg': 32632},
            'sampling': {'toposub': {'n_clusters': 5}}}

    def problems(layers, **toposub):
        cfg = json.loads(json.dumps(base))
        cfg['dem']['layers'] = layers
        cfg['sampling']['toposub'].update(toposub)
        with pytest.raises(cs.ConfigError) as e:
            cs.load_config(cfg)
        return str(e.value)

    assert 'kind' in problems({'lc': {'file': 'lc.tif'}})
    assert 'name TopoPyScale uses' in problems({'slope': {'file': 'a.tif', 'kind': 'continuous'}})
    assert 'unknown key' in problems({'lc': {'file': 'a.tif', 'kind': 'categorical', 'colour': 1}})
    assert re.search('lc is categorical', problems({'lc': {'file': 'a.tif', 'kind': 'categorical'}},
                                                   clustering_features={'elevation': 1, 'lc': 1}))
    assert 'categorical one is needed' in problems({'h': {'file': 'a.tif', 'kind': 'continuous'}},
                                                   clustering_groups='h')
    assert 'expected' in problems({'lc': 'lc.tif'})
    cfg, _ = cs.load_config({**base, 'dem': {**base['dem'], 'layers': {
        'lc': {'file': 'a.tif', 'kind': 'categorical', 'resampling': 'nearest', 'classes': {1: 'ice'}}}}})
    assert cfg.dem.layers.lc.kind == 'categorical'


def test_report_shows_the_layers(project):
    root, cfg = project
    mp = run(cfg, until='downscaling', **{'outputs.variables': ['t']})
    path = quiet(mp.report)
    text = path.read_text(encoding='utf-8')
    data = json.loads(re.search(r'id="data">(.*?)</script>', text, re.S).group(1))
    layers = {l['key']: l for l in data['layers']}
    assert layers['landcover']['kind'] == 'categorical' and layers['landcover']['classes']['10'] == 'forest'
    assert layers['canopy']['kind'] == 'continuous'
    assert {s['key'] for s in data['stats'] if s['group'] == 'Layers'} == {'landcover', 'canopy'}
    os.remove(path)
