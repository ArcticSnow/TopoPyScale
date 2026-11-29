"""
Downscaling over time: a later project.end computes only the new time steps, climate data written again only the
time steps they cover, and a run stopped half way resumes where it stopped. The store is the same, value for value,
as one computed in one go.
"""
import contextlib
import io

import numpy as np
import pandas as pd
import pytest
import xarray as xr
import zarr

import synthetic_era5 as syn
from TopoPyScale import topo_scale_zarr as tz

pytest.importorskip('rasterio')
pytest.importorskip('sklearn')

VARS = ['t', 'q', 'u', 'v', 'p', 'ws', 'wd', 'tp', 'LW', 'SW', 'SW_direct', 'SW_diffuse']


def quiet(fun, *args, **kwargs):
    with contextlib.redirect_stdout(io.StringIO()):
        return fun(*args, **kwargs)


@pytest.fixture(scope='module')
def case():
    return syn.make_era5(start='2020-06-18', n_days=3)


def day(case, i):
    return str((pd.Timestamp(case.start) + pd.Timedelta(days=i)).date())


def project(case, root, **overrides):
    from TopoPyScale.topoclass import Topoclass
    cfg = syn.write_project(case, root)
    return quiet(Topoclass, cfg, overrides=overrides or None)


@pytest.fixture
def computed(monkeypatch):
    """Time steps written to the store by process_block, as store positions."""
    steps = []
    original = tz.ClimateDownscaler.process_block

    def spy(self, p0, p1, t0, t1, era=None):
        steps.extend(range(self.time_offset + t0, self.time_offset + t1)) if p0 == 0 else None
        return original(self, p0, p1, t0, t1, era)

    monkeypatch.setattr(tz.ClimateDownscaler, 'process_block', spy)
    return steps


def reference(case, root):
    """The 3 days downscaled in one go."""
    mp = project(case, root)
    quiet(mp.run, until='downscaling')
    return mp.downscaled.load()


def assert_same(ds, ref):
    assert list(ds.time.values) == list(ref.time.values)
    for v in VARS:
        np.testing.assert_array_equal(ds[v].values, ref[v].values, err_msg=v)


def test_a_later_end_computes_only_the_new_time_steps(case, tmp_path, computed):
    ref = reference(case, tmp_path / 'ref')
    mp = project(case, tmp_path / 'p', **{'project.end': day(case, 0)})
    quiet(mp.run, until='downscaling')
    computed.clear()
    mp.update({'project.end': day(case, 2)})
    st = mp.status()
    assert st.loc['downscaling', 'state'] == 'out of date'
    assert st.loc['downscaling', 'changes'].startswith('48 time steps not downscaled yet (2020-06-19 00:00:00')
    quiet(mp.run, until='downscaling')
    # the June month of ERA5 is imported again for the longer period, with the same values for June 18: only the
    # two new days are downscaled
    assert computed == list(range(24, 72))
    assert_same(mp.downscaled, ref)
    assert mp.status().loc['downscaling', 'state'] == 'up to date'


def test_climate_data_written_again_recompute_their_time_steps(case, tmp_path, computed):
    ref = reference(case, tmp_path / 'ref')
    mp = project(case, tmp_path / 'p')
    quiet(mp.run, until='downscaling')
    # get_era5() wrote June 19 again (realtime: ERA5T revised): new stamps for its time steps
    g = zarr.open_group(str(tmp_path / 'p' / 'inputs' / 'climate' / 'ERA5.zarr'), mode='r+', use_consolidated=False)
    stamps = g['written_t'][:]
    stamps[24:48] += 1
    g['written_t'][:] = stamps
    st = mp.status()
    assert 'climate data written again' in st.loc['downscaling', 'changes']
    computed.clear()
    quiet(mp.run, until='downscaling')
    assert computed == list(range(24, 48))
    assert_same(mp.downscaled, ref)


def test_a_stopped_run_resumes_where_it_stopped(case, tmp_path, monkeypatch):
    ref = reference(case, tmp_path / 'ref')
    mp = project(case, tmp_path / 'p', **{'toposcale.time_block': 24})
    original = tz.ClimateDownscaler.process_block

    def crash(self, p0, p1, t0, t1, era=None):
        if self.time_offset + t0 >= 48:
            raise KeyboardInterrupt
        return original(self, p0, p1, t0, t1, era)

    monkeypatch.setattr(tz.ClimateDownscaler, 'process_block', crash)
    with pytest.raises(KeyboardInterrupt):
        quiet(mp.run, until='downscaling')
    monkeypatch.setattr(tz.ClimateDownscaler, 'process_block', original)
    mp = project(case, tmp_path / 'p', **{'toposcale.time_block': 24})
    assert mp.status().loc['downscaling', 'changes'] == ('24 time steps not downscaled yet (2020-06-20 00:00:00 to '
                                                         '2020-06-20 23:00:00)')
    quiet(mp.run, until='downscaling')
    assert_same(mp.downscaled, ref)


def test_the_shards_of_the_store_are_kept(case, tmp_path):
    """Extended with other point_block and time_block, the store keeps its shards (one writer per shard)."""
    ref = reference(case, tmp_path / 'ref')
    mp = project(case, tmp_path / 'p', **{'project.end': day(case, 0), 'toposcale.point_block': 2,
                                          'toposcale.time_block': 30})
    quiet(mp.run, until='downscaling')
    mp.update({'project.end': day(case, 2), 'toposcale.point_block': 3, 'toposcale.time_block': 7,
               'project.cpu_cores': 2})
    quiet(mp.run, until='downscaling')
    assert tz.store_layout(tmp_path / 'p' / 'outputs' / 'downscaled' / 'down.zarr') == (2, 30)
    assert_same(mp.downscaled, ref)


def test_an_earlier_start_or_another_setting_recomputes_the_store(case, tmp_path, computed):
    mp = project(case, tmp_path / 'p', **{'project.start': day(case, 1)})
    quiet(mp.run, until='downscaling')
    mp.update({'project.start': case.start})
    assert mp.status().loc['downscaling', 'changes'].startswith('the project starts on 2020-06-18')
    # nor can the ERA5 store grow backwards: imported again from the netcdf files
    import shutil
    shutil.rmtree(tmp_path / 'p' / 'inputs' / 'climate' / 'ERA5.zarr')
    computed.clear()
    quiet(mp.run, until='downscaling')
    assert computed == list(range(72))
    mp.update({'toposcale.LW_terrain_contribution': True})
    assert 'LW_terrain_contribution' in mp.status().loc['downscaling', 'changes']


def test_a_shorter_period_is_served_from_the_store(case, tmp_path, computed):
    mp = project(case, tmp_path / 'p')
    quiet(mp.run, until='downscaling')
    computed.clear()
    mp.update({'project.start': day(case, 1), 'project.end': day(case, 1)})
    quiet(mp.run, until='downscaling')
    assert computed == []
    assert mp.downscaled.sizes['time'] == 24 and str(mp.downscaled.time.values[0])[:10] == day(case, 1)
    with xr.open_zarr(str(tmp_path / 'p' / 'outputs' / 'downscaled' / 'down.zarr')) as ds:
        assert ds.sizes['time'] == 72
