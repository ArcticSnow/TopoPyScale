"""
mp.run(), exports of outputs.exports, and the topopyscale command.
"""
import contextlib
import io
import json

import pandas as pd
import pytest
import yaml

import synthetic_era5 as syn
from TopoPyScale import cli
from TopoPyScale import config_schema

pytest.importorskip('rasterio')
pytest.importorskip('sklearn')


def quiet(fun, *args, **kwargs):
    with contextlib.redirect_stdout(io.StringIO()):
        return fun(*args, **kwargs)


def command(*argv):
    """Exit code and printed text of topopyscale argv."""
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = cli.main(list(map(str, argv)))
    return code, out.getvalue() + err.getvalue()


@pytest.fixture(scope='module')
def case():
    return syn.make_era5(start='2020-06-18', n_days=2)


@pytest.fixture
def project(case, tmp_path):
    cfg = syn.write_project(case, tmp_path)
    cfg['outputs'] = {'exports': ['netcdf', {'fsm': {'fname_format': 'FSM_*.txt'}}]}
    return tmp_path, cfg


def new(cfg, **overrides):
    from TopoPyScale.topoclass import Topoclass
    return quiet(Topoclass, cfg, overrides=overrides or None)


def test_run_does_every_step_then_reuses_them(project):
    root, cfg = project
    mp = new(cfg)
    status = quiet(mp.run)
    assert set(status.state) == {'up to date'}
    assert (root / 'outputs' / 'output.nc').is_file()
    fsm = sorted((root / 'outputs').glob('FSM_*.txt'))
    assert len(fsm) == 4
    records = json.loads((root / 'outputs' / 'exports.json').read_text())
    assert set(records) == {'netcdf', 'fsm'} and len(records['fsm']['files']) == 4

    mtime = fsm[0].stat().st_mtime_ns
    quiet(new(cfg).run)
    assert fsm[0].stat().st_mtime_ns == mtime           # exports up to date: not rewritten
    fsm[1].unlink()
    quiet(new(cfg).run)
    assert fsm[1].is_file()                              # a missing file: export written again


def test_a_new_export_version_writes_the_files_again(project, monkeypatch):
    """Files of an export whose format changed in a release (topo_export.EXPORT_VERSIONS) are written again."""
    from TopoPyScale import topo_export as te
    root, cfg = project
    quiet(new(cfg).run)
    f = root / 'outputs' / 'output.nc'
    mtime = f.stat().st_mtime_ns
    monkeypatch.setitem(te.EXPORT_VERSIONS, 'netcdf', 2)
    quiet(new(cfg).run)
    assert f.stat().st_mtime_ns != mtime
    mtime = f.stat().st_mtime_ns
    quiet(new(cfg).run)
    assert f.stat().st_mtime_ns == mtime                 # then up to date again


def test_run_until_and_rerun_from(project):
    root, cfg = project
    mp = new(cfg)
    status = quiet(mp.run, until='sampling')
    assert status.state.to_dict() == {'dem_param': 'up to date', 'sampling': 'up to date', 'horizons': 'missing',
                                      'downscaling': 'missing'}
    quiet(mp.run, until='downscaling')
    mtime = (root / 'outputs' / 'da_horizon.nc').stat().st_mtime_ns
    quiet(mp.run, until='downscaling', rerun_from='horizons')
    assert (root / 'outputs' / 'da_horizon.nc').stat().st_mtime_ns != mtime
    with pytest.raises(ValueError, match='not a step'):
        mp.run(until='clusters')


def test_new_downscaling_rewrites_the_exports(project, case):
    root, cfg = project
    quiet(new(cfg).run)
    f = root / 'outputs' / 'output.nc'
    mtime = f.stat().st_mtime_ns
    quiet(new(cfg, **{'project.end': case.start}).run)
    assert f.stat().st_mtime_ns != mtime


def test_export_by_name(project):
    root, cfg = project
    mp = new(cfg)
    quiet(mp.run, until='downscaling')
    again = new(cfg)                                     # loads the outputs it needs
    quiet(again.export, 'snowpack')
    assert len(list((root / 'outputs').glob('smet_pt_*.smet'))) == 4
    with pytest.raises(ValueError, match='not one of'):
        again.export('fsm3')


def test_unknown_exports_are_config_errors():
    cfg = {'project': {'start': '2020-01-01', 'end': '2020-01-31'}, 'dem': {'file': 'dem.tif', 'epsg': 32632},
           'sampling': {'toposub': {'n_clusters': 3}}, 'outputs': {'exports': ['netcdf', 'cryogird', {'fsm': 3}]}}
    with pytest.raises(config_schema.ConfigError) as e:
        config_schema.load_config(cfg)
    assert "'cryogird' is not one of" in str(e.value) and 'did you mean cryogrid' in str(e.value)


# ------------------------------------------------------------------------------------------------ command line
def test_init_check_run_status(case, tmp_path):
    root = tmp_path / 'proj'
    syn.write_project(case, root)          # DEM and ERA5 files; init writes the config
    (root / 'inputs' / 'dem' / 'dem.tif').rename(tmp_path / 'my_dem.tif')
    code, text = command('init', root, '--dem', tmp_path / 'my_dem.tif', '--start', case.start, '--end', case.end,
                         '--clusters', 3)
    assert code == 0, text
    assert (root / 'inputs' / 'dem' / 'my_dem.tif').is_file()
    cfg = yaml.safe_load((root / 'config.yml').read_text())
    assert cfg['dem'] == {'file': 'my_dem.tif', 'epsg': syn.EPSG} and cfg['sampling']['toposub']['n_clusters'] == 3
    assert command('init', root, '--dem', 'my_dem.tif', '--start', case.start, '--end', case.end)[0] == 1

    config = root / 'config.yml'
    extra = ['--set', 'climate.era5.plevels=[700,850,1000]', '--set', 'dem.horizon_increments=45',
             '--set', 'project.log_file=false', '--set', 'project.verbose=false']
    code, text = command('check', config, *extra)
    assert code == 0, text
    assert '3 clusters' in text and 'missing' in text

    code, text = command('run', config, '--until', 'downscaling', *extra)
    assert code == 0, text
    assert (root / 'outputs' / 'downscaled' / 'down.zarr').exists()     # project folder: the folder of config.yml
    code, text = command('status', config, *extra)
    assert code == 0 and text.count('up to date') == 4, text
    code, text = command('status', config, '--set', 'sampling.toposub.n_clusters=4', *extra)
    assert 'toposub.n_clusters: 3 -> 4' in text and 'follows sampling' in text
    # check and status only look: a config that cleans the outputs when the project is created leaves them
    clean = ['--set', 'outputs.file.clean_outputs=true', '--set', 'outputs.file.clean_FSM=true']
    for name in ('check', 'status'):
        code, text = command(name, config, *extra, *clean)
        assert code == 0 and text.count('up to date') == 4, (name, text)
    assert (root / 'outputs' / 'downscaled' / 'down.zarr').exists()


def test_check_reports_config_errors(tmp_path):
    config = tmp_path / 'config.yml'
    config.write_text('project:\n  start: 2020-01-01\n  end: 2019-01-01\ndem:\n  file: d.tif\n  epsg: 32632\n'
                      'sampling:\n  toposub:\n    n_clusters: 3\n')
    code, text = command('check', config)
    assert code == 2 and 'is before project.start' in text
    assert command('check', tmp_path / 'missing.yml')[0] == 2
    code, text = command('check', config, '--set', 'project.end=2020-02-01')
    assert code == 1 and 'not found' in text                        # valid, but no DEM and no extent


def test_set_values_are_read_as_yaml():
    args = cli._parser().parse_args(['run', '--set', 'a.b=3', '--set', 'c=[x, y]', '--set', 'd=true',
                                     '--start', '2020-01-01', '--cores', '4'])
    o = cli.overrides_from(args)
    assert o['a.b'] == 3 and o['c'] == ['x', 'y'] and o['d'] is True and o['project.cpu_cores'] == 4
    assert str(o['project.start']) == '2020-01-01'


def test_run_uses_a_store_converted_from_netcdf_files(project, case):
    """Stores of 1.1 built from netcdf files, which get_era5() cannot extend, are used when they cover the period."""
    from TopoPyScale import fetch_era5 as fe
    root, cfg = project
    climate = root / 'inputs' / 'climate'
    quiet(fe.netcdf_to_zarr, climate / 'yearly', climate / 'ERA5.zarr')
    status = quiet(new(cfg).run, until='downscaling')
    assert set(status.state) == {'up to date'}
    later = str((pd.Timestamp(case.end) + pd.Timedelta('2D')).date())
    with pytest.raises(ValueError, match='converted from netcdf files'):
        quiet(new(cfg, **{'project.end': later}).run, until='climate')
