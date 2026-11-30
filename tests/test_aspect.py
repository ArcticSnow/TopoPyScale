"""
Aspect convention. TopoPyScale's aspect is the direction a slope faces, from south and positive towards east
(0 = south, 90 = east), the convention of its solar azimuth. aspect_from_north() gives the azimuth clockwise from north
of GIS tools, which the CROCUS and SURFEX forcing files hold.
"""
import numpy as np
import pytest

from TopoPyScale import topo_param as tp

DX = 30.
Y, X = np.meshgrid(np.arange(9)[::-1] * DX, np.arange(9) * DX, indexing='ij')    # north-up: first row northernmost
PLANES = {'south': Y, 'east': -X, 'north': -Y, 'west': X}                         # higher on the opposite side


@pytest.mark.parametrize('faces, deg, from_north', [('south', 0, 180), ('east', 90, 90), ('north', 180, 0),
                                                    ('west', 270, 270)])
def test_aspect_is_from_south_positive_east(faces, deg, from_north):
    _, aspect = tp.gradient_d8(0.3 * PLANES[faces], DX, -DX)
    assert aspect[4, 4] == pytest.approx(deg)
    _, rad = tp.gradient_d8(0.3 * PLANES[faces], DX, -DX, aspect_rad=True)
    assert rad[4, 4] == pytest.approx(np.deg2rad(deg))
    assert float(tp.aspect_from_north(np.deg2rad(deg))) == pytest.approx(from_north, abs=1e-9)
    assert float(tp.aspect_from_north(np.deg2rad(deg), degrees=False)) == pytest.approx(np.deg2rad(from_north),
                                                                                         abs=1e-12)


def test_ds_param_says_its_convention(tmp_path):
    pytest.importorskip('rasterio')
    import synthetic_era5 as syn
    from TopoPyScale.topoclass import Topoclass
    import contextlib
    import io
    cfg = syn.write_project(syn.make_era5(start='2020-06-18', n_days=1), tmp_path)
    with contextlib.redirect_stdout(io.StringIO()):
        mp = Topoclass(cfg)
        mp.compute_dem_param()
    attrs = mp.terrain.aspect.attrs
    assert attrs['units'] == 'rad' and '0 = south, pi/2 = east' in attrs['description']
    assert mp.terrain.aspect_cos.attrs['units'] == '1'
