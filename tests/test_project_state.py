"""
One place for the outputs of a project: mp.terrain, mp.points, mp.horizons and mp.downscaled, read from the outputs
folder when first used, and shared with mp.toposub and mp.plot. Creating a project downloads nothing.
"""
import contextlib
import io

import pytest
import xarray as xr

import synthetic_era5 as syn

pytest.importorskip('rasterio')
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


def test_outputs_are_read_when_first_used(project):
    root, cfg = project
    quiet(new(cfg).run)
    mp = new(cfg)
    assert mp._state == {}
    assert len(mp.points) == 4 and mp.terrain.elevation.ndim == 2
    assert mp.horizons.sizes['point_name'] == 4 and mp.downscaled.sizes['point_name'] == 4
    # the same objects, by their earlier names
    assert mp.toposub.df_centroids is mp.points and mp.toposub.ds_param is mp.terrain
    assert mp.da_horizon is mp.horizons and mp.downscaled_pts is mp.downscaled
    assert mp.plot.ds_param is mp.terrain and mp.plot.ds_down is mp.downscaled
    # set through any of them
    mp.toposub.df_centroids = mp.points.iloc[:2]
    assert len(mp.points) == 2


def test_an_out_of_date_output_read_is_reported(project, capsys):
    root, cfg = project
    quiet(new(cfg).run)
    mp = new(cfg, **{'sampling.toposub.n_clusters': 3})
    capsys.readouterr()
    assert len(mp.points) == 4
    assert 'df_centroids.pck is out of date (toposub.n_clusters: 4 -> 3)' in capsys.readouterr().out


def test_update_forgets_the_outputs_in_memory(project):
    root, cfg = project
    mp = new(cfg)
    quiet(mp.run, until='sampling')
    first = mp.points
    mp.update(sampling={'toposub': {'n_clusters': 3}})
    assert mp._state == {}
    quiet(mp.run, until='sampling')
    assert len(first) == 4 and len(mp.points) == 3


def test_creating_a_project_downloads_no_dem(project, case, monkeypatch):
    root, cfg = project
    from TopoPyScale import topoclass
    (root / 'inputs' / 'dem' / 'dem.tif').unlink()
    calls = []

    def fetch_dem(path, extent, epsg, name):
        calls.append(extent)
        syn.write_dem(root / 'inputs' / 'dem' / name, case.x0, case.y0)

    monkeypatch.setattr(topoclass.fd, 'fetch_dem', fetch_dem)
    cfg['project']['extent'] = [60.6, 60.4, 7.4, 7.6]
    mp = new(cfg)
    assert calls == [] and set(mp.status().state) == {'missing'}
    quiet(mp.compute_dem_param)
    assert calls == [{'latN': 60.6, 'latS': 60.4, 'lonW': 7.4, 'lonE': 7.6}]
    assert mp.config.project.extent == calls[0] and mp.terrain is not None
    quiet(mp.compute_dem_param)
    assert len(calls) == 1


def test_no_dem_and_no_extent_fails_when_created(project):
    root, cfg = project
    (root / 'inputs' / 'dem' / 'dem.tif').unlink()
    with pytest.raises(ValueError, match='no project.extent'):
        new(cfg)


def test_plotting_without_a_project():
    from TopoPyScale.topoclass import Plotting
    assert Plotting().ds_param is None and Plotting().ds_down is None
    ds = xr.Dataset()
    plot = Plotting(ds_param=ds)
    assert plot.ds_param is ds
    plot.ds_down = ds
    assert plot.ds_down is ds
