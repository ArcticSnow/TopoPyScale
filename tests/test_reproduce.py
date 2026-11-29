"""
Reproducing the outputs: the software that made each output (provenance.software), and outputs/reproduce.yml, the
complete configuration of the project with that software, which runs the same workflow again.
"""
import contextlib
import io

import pytest
import yaml

import synthetic_era5 as syn
from TopoPyScale import config_check
from TopoPyScale import provenance as pv
from TopoPyScale import reproduce as rp

pytest.importorskip('rasterio')
pytest.importorskip('sklearn')


def quiet(fun, *args, **kwargs):
    with contextlib.redirect_stdout(io.StringIO()):
        return fun(*args, **kwargs)


def test_software_record():
    import TopoPyScale
    sw = pv.software()
    assert sw['topopyscale'] == TopoPyScale.__version__
    assert {'python', 'platform', 'packages'} <= set(sw) and 'numpy' in sw['packages']
    assert pv.software_label({'topopyscale': '1.2.0'}) == '1.2.0'
    assert pv.software_label({'topopyscale': '1.2.0', 'commit': 'abcdef123456', 'dirty': True}) == \
        '1.2.0 (abcdef1, modified)'
    assert pv.install_command({'topopyscale': '1.2.0'}) == 'pip install "TopoPyScale==1.2.0"'
    assert pv.install_command({'topopyscale': '1.2.0', 'commit': 'abc', 'url': 'git@github.com:A/TopoPyScale.git'}) \
        == 'pip install "TopoPyScale @ git+https://github.com/A/TopoPyScale@abc"'
    assert pv._clean_url('https://user:token@github.com/A/B') == 'https://github.com/A/B'


def test_the_software_is_not_compared():
    a = pv.record('sampling', {'n_clusters': 4}, {'dem_param': 'x'})
    b = dict(a, software={'topopyscale': '0.9', 'packages': {'numpy': '1.0'}})
    assert pv.changes(a, b) == [] and pv.signature(a) == pv.signature(b) and pv.same(a, b)
    assert pv.signature({'record': a}) == pv.signature({'record': b})
    assert not pv.same(a, dict(b, settings={'n_clusters': 5}))
    # a record of TopoPyScale 1.2 before the software was recorded: the same signature
    old = {k: v for k, v in a.items() if k != 'software'}
    assert pv.signature(old) == pv.signature(a)


def test_software_changes():
    now = {'topopyscale': '1.2.0', 'commit': 'b' * 40}
    assert pv.software_changes({'topopyscale': '1.2.0', 'commit': 'b' * 40}, now) == []
    assert pv.software_changes({'topopyscale': '1.1.0'}, now) == ['TopoPyScale 1.1.0 -> 1.2.0']
    assert pv.software_changes({'topopyscale': '1.2.0', 'commit': 'a' * 40, 'dirty': True}, now) == \
        ['TopoPyScale commit aaaaaaa -> bbbbbbb', 'made with local changes of TopoPyScale, not in any commit']
    assert pv.software_changes({}, now) == []
    # the same local changes as those running: no difference; other changes, or none now: reported
    mine = dict(now, dirty=True, changes_sha='c1')
    assert pv.software_changes(dict(mine), mine) == []
    assert pv.software_changes(dict(mine, changes_sha='c2'), mine) == \
        ['made with local changes of TopoPyScale, not in any commit']
    assert pv.software_changes(dict(mine), now) == ['made with local changes of TopoPyScale, not in any commit']


def test_reproduce_yml_runs_the_same_workflow(tmp_path):
    from TopoPyScale.topoclass import Topoclass
    case = syn.make_era5(start='2020-06-18', n_days=1)
    cfg = syn.write_project(case, tmp_path)
    cfg['outputs'] = {'variables': ['t', 'SW'], 'exports': ['netcdf']}
    mp = quiet(Topoclass, cfg)
    quiet(mp.run)
    path = tmp_path / 'outputs' / rp.FILE
    text = path.read_text()
    assert text.startswith('# How the outputs of this project were made')
    data = yaml.safe_load(text)
    env = data[rp.ENV_KEY]
    assert env['topopyscale'] == pv.software()['topopyscale'] and env['install'].startswith('pip install')
    assert set(env['steps']) == {'dem_param', 'sampling', 'horizons', 'downscaling', 'export netcdf'}
    # the complete configuration: the defaults and the values worked out (pressure levels, extent) are written
    assert data['sampling']['toposub']['clustering_method'] == 'kmean'
    assert data['toposcale']['interpolation_method'] == 'idw' and data['climate']['era5']['plevels']
    assert data['project']['directory'] == str(tmp_path.resolve()) and data['outputs']['variables'] == ['t', 'SW']
    assert config_check.check_config(data) == []
    # run from it: every output is up to date, made by this TopoPyScale
    again = quiet(Topoclass, str(path))
    status = again.status()
    assert set(status.state) == {'up to date'}
    assert set(status['made with']) == {pv.software_label(pv.software())}
    # the same file, run by another TopoPyScale: a warning with the command installing the one recorded
    data[rp.ENV_KEY].update(topopyscale='0.9.0', commit=None, install='pip install "TopoPyScale==0.9.0"')
    other = tmp_path / 'other.yml'
    other.write_text(yaml.safe_dump(data, sort_keys=False))
    log = tmp_path / 'other.log'
    quiet(Topoclass, str(other), overrides={'project.log_file': str(log)})
    text = log.read_text()
    assert 'run with TopoPyScale 0.9.0' in text and 'pip install "TopoPyScale==0.9.0"' in text
    assert rp.check(rp.read(path)) == []


def test_complete_config_lists_hooks():
    import xarray as xr
    from TopoPyScale import config_schema as cs
    cfg = cs.complete({'project': {'start': '2020-01-01', 'end': '2020-01-02'}, 'dem': {'file': 'd.tif', 'epsg': 1},
                       'toposcale': {'SW_terrain_albedo': xr.DataArray([0.3], dims='point_name')}})
    out, hooks = rp.complete_config(cfg)
    assert hooks == ['toposcale.SW_terrain_albedo'] and out['toposcale']['SW_terrain_albedo'].startswith('array:')
    assert out['toposcale']['diffuse_model'] == 'isotropic'
