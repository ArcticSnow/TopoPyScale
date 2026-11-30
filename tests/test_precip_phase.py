"""
Split of the precipitation into snowfall and rainfall (toposcale.precip_phase): the wet-bulb temperature, the ramp,
what it takes, its checks, and the store that holds it.
"""
import contextlib
import io

import numpy as np
import pytest
import xarray as xr

import synthetic_era5 as syn
from TopoPyScale import config_schema as cs
from TopoPyScale import topo_checks as tc
from TopoPyScale import toposcale_core as core
from TopoPyScale import variables as tv


def quiet(fun, *args, **kwargs):
    with contextlib.redirect_stdout(io.StringIO()):
        return fun(*args, **kwargs)


def q_of(t_c, rh, p):
    """Specific humidity of air at t_c [deg C], relative humidity rh [%] and pressure p [Pa] (Magnus)."""
    e = rh / 100 * 610.94 * np.exp(17.625 * t_c / (243.04 + t_c))
    return core.EPS * e / (p - (1 - core.EPS) * e)


def stull(t_c, rh):
    """Wet-bulb temperature at sea level of Stull (2011), within about 1 K of the psychrometric value."""
    return (t_c * np.arctan(0.151977 * (rh + 8.313659) ** 0.5) + np.arctan(t_c + rh) - np.arctan(rh - 1.676331)
            + 0.00391838 * rh ** 1.5 * np.arctan(0.023101 * rh) - 4.686035)


# ------------------------------------------------------------------------------------------------ wet-bulb temperature
def test_wet_bulb_temperature():
    p = 101325.
    assert core.wet_bulb_temperature(293.15, p, q_of(20., 50., p)) - 273.15 == pytest.approx(13.8, abs=0.1)
    t, rh = np.meshgrid(np.arange(-10., 41., 5.), np.arange(30., 100., 10.))
    tw = core.wet_bulb_temperature(t + 273.15, np.full_like(t, p), q_of(t, rh, p)) - 273.15
    assert np.abs(tw - stull(t, rh)).max() < 1.
    assert (tw <= t).all()
    saturated = core.wet_bulb_temperature(t + 273.15, np.full_like(t, p), q_of(t, 100., p)) - 273.15
    np.testing.assert_allclose(saturated, t, atol=1e-6)
    # thinner air: more evaporative cooling for the same temperature and relative humidity
    high = core.wet_bulb_temperature(278.15, 70000., q_of(5., 50., 70000.))
    low = core.wet_bulb_temperature(278.15, p, q_of(5., 50., p))
    assert high < low


# ----------------------------------------------------------------------------------------------------------- ramp
def test_ramp_on_the_air_temperature():
    tp = np.ones(5)
    t = np.array([-3., -0.5, 1., 2.5, 5.]) + 273.15
    snow, rain = core.precip_phase(tp, t, method='air_temperature')
    np.testing.assert_allclose(snow, [1., 1., 0.5, 0., 0.])
    np.testing.assert_allclose(snow + rain, tp)


def test_wet_bulb_snows_in_dry_air_above_freezing_but_not_when_warm():
    p = np.full(3, 80000.)
    t = np.array([1.5, 3.5, 4.5]) + 273.15
    q = q_of(t - 273.15, 30., p)
    snow, rain = core.precip_phase(np.ones(3), t, p, q, method='wet_bulb')
    air, _ = core.precip_phase(np.ones(3), t, method='air_temperature')
    assert snow[0] == 1. and air[0] < 1.           # dry air at 1.5 degC: all snow on the wet-bulb temperature
    assert snow[1] > air[1]
    assert snow[2] == 0.                            # above t_air_max = 4 degC: all rain
    np.testing.assert_allclose(snow + rain, 1.)
    with pytest.raises(ValueError, match='t_rain'):
        core.precip_phase(np.ones(3), t, method='air_temperature', t_snow=2., t_rain=1.)


# ------------------------------------------------------------------------------------------------ what it takes
def test_dependencies():
    n = tv.resolve(['snowfall'], precip_phase='wet_bulb')
    assert n.targets == ['snowfall'] and n.compute == {'snowfall', 'tp', 't', 'p', 'q'}
    assert n.plev == ['z', 't', 'q'] and n.surf == ['z_surf', 'tp'] and not n.solar
    n = tv.resolve(['rainfall'], precip_phase='air_temperature')
    assert n.compute == {'rainfall', 'tp', 't'} and n.plev == ['z', 't']
    assert tv.resolve('all', precip_phase='wet_bulb').targets[-2:] == ['snowfall', 'rainfall']
    assert tv.resolve(['tp'], precip_phase='wet_bulb').targets == ['tp', 'snowfall', 'rainfall']
    assert 'snowfall' not in tv.resolve('all').targets
    with pytest.raises(ValueError, match='precip_phase'):
        tv.resolve(['snowfall'])


def test_config_checks():
    base = {'project': {'start': '2020-01-01', 'end': '2020-01-02'}, 'dem': {'file': 'dem.tif', 'epsg': 32632},
            'sampling': {'toposub': {'n_clusters': 5}}}
    with pytest.raises(cs.ConfigError, match='snowfall split tp by temperature'):
        cs.load_config(dict(base, outputs={'variables': ['t', 'snowfall']}))
    with pytest.raises(cs.ConfigError, match='t_rain: 0 must be above t_snow'):
        cs.load_config(dict(base, toposcale={'precip_phase': {'method': 'wet_bulb', 't_snow': 1, 't_rain': 0}}))
    with pytest.raises(cs.ConfigError, match='precip_phase.method'):
        cs.load_config(dict(base, toposcale={'precip_phase': {'method': 'wetbulb'}}))
    cfg, _ = cs.load_config(dict(base, toposcale={'precip_phase': {'method': 'wet_bulb'}},
                                 outputs={'variables': ['snowfall']}))
    assert cfg['toposcale']['precip_phase'] == {'method': 'wet_bulb', 't_snow': -0.5, 't_rain': 2.5, 't_air_max': 4.}
    assert set(cs.SCHEMA['toposcale.precip_phase.method'].choices) == {'none'} | set(core.PHASE_METHODS)


def test_checks_of_the_split():
    tp = np.array([[1., 2., 0.]])
    ds = xr.Dataset({'tp': (('point_name', 'time'), tp), 'snowfall': (('point_name', 'time'), [[1., 0.5, 0.]]),
                     'rainfall': (('point_name', 'time'), [[0., 1.5, 0.]])})
    rows = {r['check']: r for r in tc.check_precipitation(ds)}
    assert rows['phase_sum']['n_fail'] == 0 and rows['phase_non_negative']['n_fail'] == 0
    ds['rainfall'][0, 1] = 1.
    assert {r['check']: r for r in tc.check_precipitation(ds)}['phase_sum']['n_fail'] == 1


# ------------------------------------------------------------------------------------------------ in a project
@pytest.fixture(scope='module')
def case():
    return syn.make_era5(start='2020-06-18', n_days=2, T0_mean=284., tp_mm=np.full(48, 1.))


def test_project_stores_the_split(case, tmp_path):
    pytest.importorskip('rasterio')
    from TopoPyScale.topoclass import Topoclass
    cfg = syn.write_project(case, tmp_path)
    mp = quiet(Topoclass, cfg)
    assert 'precip_phase' not in mp._expected('downscaling')['settings']['toposcale']   # off: as in 1.2
    quiet(mp.run)
    assert 'snowfall' not in mp.downscaled
    cfg['toposcale'] = {'precip_phase': {'method': 'wet_bulb'}}
    mp = quiet(Topoclass, cfg)
    assert mp.status().loc['downscaling', 'state'] != 'up to date'                     # on: downscaled again
    quiet(mp.run)
    ds = mp.downscaled.load()
    np.testing.assert_allclose(ds.snowfall + ds.rainfall, ds.tp, rtol=1e-5, atol=1e-6)
    assert float(ds.snowfall.sum()) > 0 and float(ds.rainfall.sum()) > 0
    assert ds.snowfall.attrs['units'] == ds.tp.attrs['units'] and 'wet-bulb' in ds.snowfall.attrs['comment']
    t = ds.t.values - 273.15
    assert float(ds.snowfall.values[t > 4.].sum()) == 0.
