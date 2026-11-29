"""
The configuration tools: help and groups of the keys (config_ui), the interactive topopyscale init (config_wizard)
and the data of the config builder of the documentation.
"""
import argparse
import datetime

import pytest
import yaml

import synthetic_era5 as syn
from TopoPyScale import cli
from TopoPyScale import config_schema as cs
from TopoPyScale import config_ui as ui
from TopoPyScale import config_wizard as cw


def test_every_key_has_help_a_group_and_valid_conditions():
    rows = ui.keys()
    assert sorted(r['key'] for r in rows) == sorted(cs.SCHEMA)
    assert all(r['help'] for r in rows), [r['key'] for r in rows if not r['help']]
    groups = [t for t, _ in ui.ESSENTIAL] + [t for t, _ in ui.ADVANCED]
    assert {r['group'] for r in rows} <= set(groups)
    for key, (other, values) in ui.WHEN.items():
        assert other in cs.SCHEMA and (key in cs.SCHEMA or any(k.startswith(key) for k in cs.SCHEMA))
    assert ui.applies('sampling.toposub.n_clusters', {}) and not ui.applies('sampling.points.csv_file', {})
    assert ui.applies('toposcale.wind_downscaling.slope_weight', {'toposcale.wind_downscaling.terrain': 'Liston_Elder'})
    assert not ui.applies('toposcale.LW_terrain_temperature', {})


def test_config_yaml_round_trip():
    values = {'project.start': datetime.date(2020, 1, 1), 'project.end': '2020-01-31', 'dem.file': 'dem.tif',
              'dem.epsg': 32632, 'sampling.toposub.n_clusters': 30, 'climate.era5.plevels': [700, 850],
              'outputs.exports': [{'cryogrid': {'precip_partition': 'continuous'}}],
              'sampling.toposub.clustering_features': {'x': 1, 'y': 1}, 'toposcale.surface_effect.method': 'dreamit',
              'toposcale.wind_downscaling.surface_blend': 'surface_effect', ui.CPU_CORES: 4}
    text = ui.config_yaml(values, header='a project')
    assert text.startswith('# a project') and '# number of cluster' in text
    cfg, messages = cs.load_config(yaml.safe_load(text))
    assert messages == []
    for key, value in values.items():
        assert cs._get(cfg, key) == value, key


def scripted(rules):
    """ask(): the answer of the first rule whose text is in the prompt (each rule used once), else Enter."""
    rules = list(rules)
    prompts = []

    def ask(prompt):
        prompts.append(prompt)
        for i, (text, answer) in enumerate(rules):
            if text in prompt:
                rules.pop(i)
                return answer
        return ''
    ask.prompts = prompts
    ask.rules = rules
    return ask


@pytest.fixture
def dem(tmp_path):
    pytest.importorskip('rasterio')
    path = tmp_path / 'source' / 'my_dem.tif'
    path.parent.mkdir()
    syn.write_dem(path, 400000., 6700000.)
    return path


def test_wizard_asks_checks_and_writes_a_valid_config(dem, tmp_path):
    folder = tmp_path / 'project'
    said = []
    ask = scripted([
        ('DEM', str(tmp_path / 'nowhere.tif')), ('DEM', str(dem)),
        ('first day', 'yesterday'), ('first day', '2020-01-01'),
        ('last day', '2019-12-31'), ('last day', '2020-01-31'),
        ('CPU cores', '2'),
        ('number of clusters', '0'), ('number of clusters', '30'),
        ('target variables', 't, SW, foo'), ('target variables', 't SW'),
        ('exports', 'netcdf'),
        ('advanced options', 'y'),
        ('Radiation:', 'y'), ('LW_terrain_contribution', 'true'), ('LW_terrain_temperature', 'airr'),
        ('LW_terrain_temperature', '265'),
        ('Wind:', 'y'), ('surface_blend [', ''), ('terrain [', 'helbig'),
        # helbig needs the blend: the check of the whole config asks terrain and surface_blend again
        ('terrain [helbig]', ''), ('surface_blend [', '1'),
    ])
    path = cw.Wizard(folder, ask=ask, say=said.append).run()
    assert ask.rules == [], ask.rules
    text = path.read_text()
    cfg, messages = cs.load_config(path, {'project.directory': str(folder)})
    assert messages == []
    c = cfg
    assert (c.dem.file, c.dem.epsg, c.sampling.toposub.n_clusters) == ('my_dem.tif', syn.EPSG, 30)
    assert str(c.project.start) == '2020-01-01' and str(c.project.end) == '2020-01-31'
    assert c.outputs.variables == ['t', 'SW'] and c.outputs.exports == ['netcdf']
    assert c.project.parallelization.setting.multicore.CPU_cores == 2
    assert (c.toposcale.LW_terrain_contribution, c.toposcale.LW_terrain_temperature) == (True, 265)
    assert (c.toposcale.wind_downscaling.terrain, c.toposcale.wind_downscaling.surface_blend) == ('helbig', 1)
    assert (folder / 'inputs' / 'dem' / 'my_dem.tif').is_file()
    # the answers that were refused, and why
    out = '\n'.join(said)
    for reason in ['nowhere.tif not found', 'yesterday is not a date', 'the last day is before the first',
                   '0 is below 1', "'foo' is not a downscaled variable", 'did you mean air',
                   'helbig downscales the ERA5 10 m wind']:
        assert reason in out, reason
    assert 'what they take' in out and 'horizons and solar geometry: yes' in out
    # only what differs from the defaults is written, with its help
    assert 'interpolation_method' not in text and 'LW_terrain_contribution: true' in text
    assert '# number of cluster' in text and text.startswith('# TopoPyScale')


def test_wizard_points_and_climate_keys(dem, tmp_path):
    csv = tmp_path / 'source' / 'stations.csv'
    csv.write_text('station,x,y\nA,400000,6700000\n')
    ask = scripted([('DEM', str(dem)), ('first day', '2020-01-01'), ('last day', '2020-01-02'),
                    ('method', 'points'), ('csv of the points', str(csv)), ('column of the point names', 'nope'),
                    ('column of the point names', 'station'), ('advanced options', 'y'),
                    ('Climate data', 'y'), ('climate.era5.timestep', '3h'), ('climate.era5.plevels', '700, 850'),
                    ('climate.era5.data_repository', 'gdex')])
    path = cw.Wizard(tmp_path / 'p', ask=ask, say=lambda s: None).run()
    assert ask.rules == []
    cfg, _ = cs.load_config(path)
    assert cfg.sampling.method == 'points' and cfg.sampling.points.name_column == 'station'
    assert cfg.climate.era5.timestep == '3h' and cfg.climate.era5.plevels == [700, 850]
    assert cfg.climate.era5.data_repository == 'gdex'
    # the gdex root is asked only with gdex, the CDS format only with cds
    assert any('gdex_root' in p for p in ask.prompts) and not any('cds_download_format' in p for p in ask.prompts)


def test_cli_init_asks_what_is_missing(dem, tmp_path, capsys):
    args = argparse.Namespace(folder=str(tmp_path / 'q'), dem=str(dem), epsg=None, start='2020-01-01', end=None,
                              clusters=None, points=None, name_column=None, cores=None, interactive=False,
                              force=False)
    ask = scripted([('last day', '2020-02-01'), ('advanced options', 'n')])
    assert cli._init(args, ask=ask) == 0
    cfg, _ = cs.load_config(tmp_path / 'q' / 'config.yml')
    assert str(cfg.project.end) == '2020-02-01' and cfg.sampling.toposub.n_clusters == 50
    # the values given are the defaults of the questions
    assert any('first day (YYYY-MM-DD) [2020-01-01]' in p for p in ask.prompts)
    # not in a terminal, and something missing: an error, nothing written
    args.folder, args.dem = str(tmp_path / 'r'), None
    assert cli._init(args) == 1 and 'are needed' in capsys.readouterr().err
    assert not (tmp_path / 'r' / 'config.yml').exists()


def test_builder_data():
    data = ui.ui_data()
    assert data['groups'][:3] == ['Project', 'Sampling', 'Outputs']
    assert {k['key'] for k in data['keys']} == set(cs.SCHEMA)
    assert data['variables']['rules']['SW']['solar'] is True and 'fsm' in data['variables']['exports']
    import json
    json.dumps(data)      # plain JSON
