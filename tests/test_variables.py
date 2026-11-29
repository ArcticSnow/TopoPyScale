"""
Target variables: what each downscaled variable takes (variables.py), and the same values whatever the targets.
"""
import contextlib
import io

import numpy as np
import pandas as pd
import pytest
import xarray as xr

import synthetic_era5 as syn
from TopoPyScale import topo_scale_zarr as tz
from TopoPyScale import variables as tv

G = 9.81


def quiet(fun, *args, **kwargs):
    with contextlib.redirect_stdout(io.StringIO()):
        return fun(*args, **kwargs)


# ------------------------------------------------------------------------------------------------ dependency table
def test_temperature_alone_takes_two_pressure_level_fields():
    n = tv.resolve(['t'])
    assert n.targets == ['t'] and n.plev == ['z', 't'] and n.surf == [] and n.dem == set() and not n.solar


def test_shortwave_takes_pressure_horizons_and_the_dem():
    n = tv.resolve(['SW'])
    assert n.plev == ['z', 't'] and n.surf == ['sp', 'ssrd'] and n.dem == {'slope', 'aspect', 'svf'}
    assert n.solar and n.horizons and n.compute == {'SW', 'p'}
    assert tv.resolve(['SW'], direct_diffuse='era5').surf == ['sp', 'ssrd', 'fdir']
    assert tv.resolve(['SW'], terrain_albedo=True).targets == ['SW', 'SW_terrain']
    assert tv.resolve(['t'], terrain_albedo=True).targets == ['t']


def test_precipitation_takes_no_pressure_level():
    n = tv.resolve(['tp'])
    assert n.plev == [] and n.surf == ['z_surf', 'tp'] and not n.solar


def test_longwave_and_the_surface_effect():
    n = tv.resolve(['LW'])
    assert n.compute == {'LW', 't', 'q', 'p'} and n.plev == ['z', 't', 'q']
    assert n.surf == ['sp', 't2m', 'd2m', 'strd'] and n.dem == {'svf', 'slope'} and not n.solar
    # the correction couples t and q, from the ERA5 2 m fields at the ERA5 surface
    n = tv.resolve(['t'], surface_effect=True)
    assert n.compute == {'t', 'q', 'p'} and n.plev == ['z', 't', 'q'] and n.surf == ['z_surf', 'sp', 't2m', 'd2m']
    n = tv.resolve(['t'], surface_effect=True, diagnostics=True)
    assert n.targets == ['t', 't_pl', 'dT_surf', 'dTd_surf'] and n.added
    assert tv.resolve(['p'], surface_effect=True).plev == ['z', 't']
    with pytest.raises(ValueError, match='diagnostics of the surface'):
        tv.resolve(['t_pl'])


def test_wind_options_exports_and_features():
    assert tv.resolve(['ws']).plev == ['z', 'u', 'v']
    assert tv.resolve(['ws'], wind_blend=True).surf == ['u10', 'v10']
    assert tv.resolve(['ws'], wind_terrain=True).dem == {'slope', 'aspect'}
    assert tv.resolve(['ws'], wind_terrain='liston_elder').dem == {'slope', 'aspect'}
    n = tv.resolve(['u'], wind_terrain='helbig')
    assert n.dem == set() and n.compute == {'u', 'v'} and n.plev == ['z', 'u', 'v'] and n.surf == ['u10', 'v10']
    n = tv.resolve(['t'], exports=[('fsm', ('t', 'q', 'p', 'ws', 'tp', 'SW', 'LW'))])
    assert n.targets == ['t', 'q', 'p', 'tp', 'ws', 'LW', 'SW'] and n.added == {'the fsm export':
                                                                                 ['q', 'p', 'ws', 'tp', 'SW', 'LW']}
    assert tv.resolve(['t'], features=['x', 'y', 'elevation', 'aspect_cos', 'svf']).dem == {'aspect', 'svf'}


def test_all_and_unknown_names():
    assert tv.resolve('all').targets == tv.OUTPUTS and tv.resolve(None).targets == tv.OUTPUTS
    assert tv.resolve('all').solar and tv.resolve('t').targets == ['t']
    with pytest.raises(ValueError, match='Tair not downscaled'):
        tv.resolve(['t', 'Tair'])


# ------------------------------------------------------------------------------------- same values, whatever asked
@pytest.fixture(scope='module')
def case():
    return syn.make_era5(start='2020-06-18', n_days=2, cloud=[1, .5])


@pytest.fixture(scope='module')
def setup(case, tmp_path_factory):
    wd = tmp_path_factory.mktemp('vars')
    plev = case.plev.copy(deep=True)
    plev['z'] = plev.z * G
    surf = case.surf.rename({'z': 'z_surf'}).copy(deep=True)
    surf['z_surf'] = surf.z_surf * G
    surf['fdir'] = surf.ssrd * 0.6
    surf['u10'], surf['v10'] = plev.u.isel(level=-1) * 0.5, plev.v.isel(level=-1) * 0.5
    store = wd / 'era5.zarr'
    xr.merge([plev, surf.drop_vars('level', errors='ignore')]).astype('float32').to_zarr(store, mode='w',
                                                                                        zarr_format=3)
    rows = [syn.make_point(case, name='001', dx=800., elevation=1300.),
            syn.make_point(case, name='002', dx=-3000., dy=2500., elevation=2100., slope_deg=30., aspect_deg=20.,
                           svf=0.85),
            syn.make_point(case, name='003', dx=2000., dy=-1500., elevation=2600., slope_deg=40., aspect_deg=-100.,
                           svf=0.7)]
    return wd, store, rows


def run(case, setup, name, varout=None, **kw):
    wd, store, rows = setup
    df = pd.DataFrame([vars(r) for r in rows])
    cd = tz.ClimateDownscaler(store, wd / 'down', df, syn.horizon_da(rows, 5.), None, syn.EPSG, case.start, case.end,
                              '1h', store_name=f'{name}.zarr', varout=varout, **kw)
    return quiet(cd.downscale).load(), cd


OPTIONS = {
    'default': {},
    'radiation': dict(lw_terrain_flag=True, lw_terrain_temperature='air', diffuse_model='hay_davies',
                      terrain_albedo=0.3, direct_diffuse='era5', precip_lapse_rate_flag=True),
    'surface': dict(surface_effect={'weight': np.array([0.2, 0.6, 0.9]), 'dewpoint': True, 'lw_consistent': True,
                                    'diagnostics': True}, lw_terrain_flag=True),
    'wind': dict(wind={'terrain': 'liston_elder', 'blend': np.array([0.3, 0.5, 0.1]),
                       'curvature': np.array([0.1, -0.2, 0.3]), 'slope_scale': 1.2, 'slope_weight': 0.58,
                       'curvature_weight': 0.42}),
    'wind_helbig': dict(wind={'terrain': 'helbig', 'blend': np.array([0.3, 0.5, 0.1]),
                              'fine': np.array([1.2, 0.8, 1.0])}),
}


@pytest.mark.parametrize('option', list(OPTIONS))
def test_each_variable_alone_is_the_same_as_with_all(case, setup, option):
    full, cd_full = run(case, setup, f'{option}_all', **OPTIONS[option])
    assert cd_full.needs.solar
    for v in [v for v in full.data_vars if v in tv.KNOWN]:
        one, cd = run(case, setup, f'{option}_{v}', varout=[v], **OPTIONS[option])
        assert v in one.data_vars and set(one.data_vars) <= set(full.data_vars)
        for w in one.data_vars:
            np.testing.assert_array_equal(one[w].values, full[w].values, err_msg=f'{option}: {w} with {v} alone')
        if v not in tv.SHORTWAVE:
            assert not cd.needs.solar, f'{v} computed the solar geometry'


def test_a_store_with_only_what_temperature_takes(case, setup, tmp_path):
    """Only z and t on pressure levels: enough for t and p, not for SW."""
    wd, store, rows = setup
    small = tmp_path / 'small.zarr'
    with xr.open_zarr(store) as ds:
        ds[['z', 't']].load().to_zarr(small, mode='w', zarr_format=3)
    df = pd.DataFrame([vars(r) for r in rows])
    cd = tz.ClimateDownscaler(small, tmp_path, df, None, None, syn.EPSG, case.start, case.end, '1h',
                              varout=['t', 'p'])
    out = quiet(cd.downscale).load()
    full, _ = run(case, setup, 'tp_ref', varout=['t', 'p'])
    np.testing.assert_array_equal(out.t.values, full.t.values)
    assert set(out.data_vars) == {'t', 'p'}
    with pytest.raises(ValueError, match='missing from the ERA5 store'):
        tz.ClimateDownscaler(small, tmp_path, df, syn.horizon_da(rows, 5.), None, syn.EPSG, case.start, case.end,
                             '1h', varout=['SW'], store_name='sw.zarr')


# ------------------------------------------------------------------------------------------------ whole projects
NO_SVF = {'x': 1, 'y': 1, 'elevation': 1, 'slope': 1, 'aspect_cos': 1, 'aspect_sin': 1}


def project(case, root, **overrides):
    from TopoPyScale.topoclass import Topoclass
    cfg = syn.write_project(case, root)
    cfg['sampling']['toposub']['clustering_features'] = NO_SVF
    return quiet(Topoclass, cfg, overrides=overrides or None)


def test_a_temperature_project_takes_only_what_temperature_needs(case, tmp_path):
    from TopoPyScale import variables as tv
    full = project(case, tmp_path / 'full')
    quiet(full.run, until='downscaling')
    mp = project(case, tmp_path / 't', **{'outputs.variables': ['t']})
    status = quiet(mp.run, until='downscaling')
    assert status.loc['horizons', 'state'] == 'not needed' and status.loc['downscaling', 'state'] == 'up to date'
    root = tmp_path / 't'
    assert not (root / 'outputs' / 'da_horizon.nc').exists()
    with xr.open_dataset(root / 'outputs' / 'ds_param.nc', engine='h5netcdf') as ds:
        assert 'svf' not in ds and 'slope' in ds                    # the sky view factor is not computed
    with xr.open_zarr(root / 'inputs' / 'climate' / 'ERA5.zarr') as era:
        fields = {v for v in era.data_vars if not v.startswith(('filled_', 'written'))}
    assert fields == {'z', 't'}                                       # imported from the netcdf files: z and t only
    assert set(mp.downscaled.data_vars) == {'t'}
    np.testing.assert_array_equal(mp.downscaled.t.values, full.downscaled.t.values)

    # then the shortwave: the sky view factor, the points with it, the horizons, sp and ssrd
    mp.update({'outputs.variables': ['t', 'SW']})
    st = mp.status()
    assert st.loc['sampling', 'state'] == 'out of date' and 'svf' in st.loc['sampling', 'changes']
    assert st.loc['horizons', 'state'] == 'missing'
    quiet(mp.run, until='downscaling')
    with xr.open_zarr(root / 'inputs' / 'climate' / 'ERA5.zarr') as era:
        fields = {v for v in era.data_vars if not v.startswith(('filled_', 'written'))}
    assert fields == {'z', 't', 'z_surf', 'sp', 'ssrd'}
    assert set(mp.downscaled.data_vars) == {'t', 'SW'}
    for v in ['t', 'SW']:
        np.testing.assert_array_equal(mp.downscaled[v].values, full.downscaled[v].values, err_msg=v)
    assert set(mp.status().state) == {'up to date'}
    assert tv.from_config(mp.config).targets == ['t', 'SW']


def test_exports_add_what_they_read(case, tmp_path):
    mp = project(case, tmp_path, **{'outputs.variables': ['t'], 'outputs.exports': ['fsm']})
    needs = mp.needs
    assert needs.targets == ['t', 'q', 'p', 'tp', 'ws', 'LW', 'SW'] and 'the fsm export' in needs.added
    assert needs.solar and needs.svf


def test_check_shows_what_the_targets_take(case, tmp_path):
    from TopoPyScale import cli
    import yaml
    cfg = syn.write_project(case, tmp_path)
    cfg['outputs'] = {'variables': ['tp']}
    config = tmp_path / 'config.yml'
    config.write_text(yaml.safe_dump(cfg))
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        assert cli.main(['check', str(config)]) == 0
    text = out.getvalue()
    assert 'downscaled: tp' in text and 'ERA5 pressure levels: none' in text and 'not needed' in text


def test_unknown_variables_are_config_errors():
    from TopoPyScale import config_schema
    cfg = {'project': {'start': '2020-01-01', 'end': '2020-01-31'}, 'dem': {'file': 'dem.tif', 'epsg': 32632},
           'sampling': {'toposub': {'n_clusters': 3}}, 'outputs': {'variables': ['t', 'Sw']}}
    with pytest.raises(config_schema.ConfigError, match="'Sw' is not a downscaled variable \\(did you mean SW"):
        config_schema.load_config(cfg)


def test_every_export_declares_what_it_reads():
    from TopoPyScale import topo_export as te
    assert set(te.EXPORT_VARIABLES) == set(te.EXPORTS)
    assert all(set(v) <= set(tv.KNOWN) for v in te.EXPORT_VARIABLES.values())


def test_physics_checks_run_on_any_variable_alone(case, tmp_path):
    from TopoPyScale import topo_checks as tc
    mp = project(case, tmp_path)
    quiet(mp.run, until='downscaling')
    for v in ['t', 'p', 'ws', 'tp', 'LW', 'SW', 'w']:
        report = quiet(tc.run_all_checks, mp.downscaled[[v]], df_centroids=mp.points, ds_param=mp.terrain,
                       epsg=syn.EPSG)
        assert not (report.status == 'error').any(), v
