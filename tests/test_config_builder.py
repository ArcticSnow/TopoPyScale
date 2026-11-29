"""
The config builder of the documentation (doc/docs/config_builder): its data is that of the code, and its script
(run with node) gives the same dependency table, the same checks and a config.yml that TopoPyScale reads as built.
"""
import json
import random
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from TopoPyScale import config_schema as cs
from TopoPyScale import variables as tv
from TopoPyScale import topo_export as te

ROOT = Path(__file__).resolve().parents[1]
BUILDER = ROOT / 'doc' / 'docs' / 'config_builder'
sys.path.insert(0, str(ROOT / 'doc'))
import make_config_builder  # noqa: E402

HARNESS = r"""
const fs = require('fs');
global.window = {};
eval(fs.readFileSync(process.argv[2], 'utf8'));
const C = require(process.argv[3])(window.TPS_CONFIG);
const cases = JSON.parse(fs.readFileSync(0, 'utf8'));
const out = cases.map(function (c) {
  try {
    if (c.kind === 'resolve') return {ok: C.resolve(c.variables, c.options)};
    if (c.kind === 'check') return {ok: C.checkAll(c.values)};
    if (c.kind === 'yaml') return {ok: C.toYaml(c.values, ['test'])};
  } catch (e) { return {error: e.message}; }
});
process.stdout.write(JSON.stringify(out));
"""


def node(cases, tmp_path):
    exe = shutil.which('node')
    if exe is None:
        pytest.skip('node is not installed')
    harness = tmp_path / 'harness.js'
    harness.write_text(HARNESS)
    out = subprocess.run([exe, str(harness), str(BUILDER / 'data.js'), str(BUILDER / 'builder.js')],
                         input=json.dumps(cases), capture_output=True, text=True, timeout=60)
    assert out.returncode == 0, out.stderr
    return json.loads(out.stdout)


def test_data_is_up_to_date():
    assert (BUILDER / 'data.js').read_text() == make_config_builder.text(), \
        'doc/docs/config_builder/data.js is out of date: run python doc/make_config_builder.py'


def random_options(rng):
    exports = rng.sample(list(te.EXPORTS), rng.randint(0, 2))
    return {'surface_effect': rng.random() < 0.3, 'diagnostics': rng.random() < 0.2,
            'wind_blend': rng.random() < 0.3, 'wind_terrain': rng.choice(['none', 'liston_elder', 'helbig']),
            'direct_diffuse': rng.choice(['empirical', 'era5']), 'terrain_albedo': rng.random() < 0.3,
            'exports': [[e, list(te.EXPORT_VARIABLES.get(e, ()))] for e in exports],
            'features': rng.sample(['x', 'y', 'elevation', 'slope', 'aspect_cos', 'aspect_sin', 'svf'],
                                   rng.randint(0, 4))}


def test_the_dependency_table_is_that_of_variables_py(tmp_path):
    rng = random.Random(4)
    cases = []
    for i in range(300):
        variables = 'all' if i % 10 == 0 else rng.sample(tv.KNOWN, rng.randint(1, 5))
        cases.append({'kind': 'resolve', 'variables': variables, 'options': random_options(rng)})
    results = node(cases, tmp_path)
    for case, res in zip(cases, results):
        o = case['options']
        try:
            n = tv.resolve(case['variables'], exports=[tuple(e) for e in o['exports']],
                           **{k: v for k, v in o.items() if k != 'exports'})
        except ValueError as e:
            assert 'error' in res, (case, str(e))
            continue
        assert 'ok' in res, (case, res)
        js = res['ok']
        assert js['targets'] == n.targets and set(js['compute']) == n.compute, case
        assert (js['plev'], js['surf'], set(js['dem']), js['solar']) == (n.plev, n.surf, n.dem, n.solar), case
        assert [tuple(a) for a in js['added']] == [(k, v) for k, v in n.added.items()], case


VALID = {'project.start': '2020-01-01', 'project.end': '2020-01-31', 'dem.file': 'dem.tif', 'dem.epsg': 32632,
         'sampling.toposub.n_clusters': 30}


def as_config(values):
    cfg = {}
    for key, value in values.items():
        cs._set(cfg, key.replace(cs.CLIMATE, 'climate.era5'), value)
    return cfg


CHECKS = [
    ({}, True),
    ({'sampling.toposub.n_clusters': 0}, False),
    ({'project.end': '2019-12-31'}, False),
    ({'toposcale.wind_downscaling.terrain': 'helbig'}, False),
    ({'toposcale.wind_downscaling.terrain': 'helbig', 'toposcale.wind_downscaling.surface_blend': 1}, True),
    ({'toposcale.wind_downscaling.surface_blend': 'surface_effect'}, True),
    ({'toposcale.wind_downscaling.surface_blend': 1.5}, False),
    ({'toposcale.LW_terrain_contribution': True, 'toposcale.LW_terrain_temperature': 265}, True),
    ({'toposcale.LW_terrain_contribution': True, 'toposcale.LW_terrain_temperature': 'warm'}, False),
    ({'toposcale.diffuse_model': 'hay-davies'}, False),
    ({'outputs.variables': ['t', 'foo']}, False),
    ({'outputs.variables': ['t_pl']}, False),
    ({'outputs.variables': ['t_pl'], 'toposcale.surface_effect.diagnostics': True}, True),
    ({'outputs.exports': ['fsm', 'netcdf']}, True),
    ({'outputs.exports': ['fms']}, False),
    ({'climate.<source>.plevels': [700, 850], 'climate.<source>.timestep': '3h'}, True),
    ({'dem.horizon_increments': 200}, False),
    ({'sampling.method': 'points', 'sampling.points.csv_file': 'pts.csv'}, True),
    ({'sampling.method': 'points'}, False),
    ({'toposcale.physics_checks': 'warning'}, True),
    ({'toposcale.SW_terrain_albedo': -0.1}, False),
]


@pytest.mark.parametrize('values, valid', CHECKS)
def test_the_checks_are_those_of_load_config(values, valid, tmp_path):
    values = {**VALID, **values}
    js = node([{'kind': 'check', 'values': values}], tmp_path)[0]['ok']
    try:
        cfg, _ = cs.load_config(as_config(values))
        from TopoPyScale import variables as tvar
        tvar.from_config(cfg)
        py_valid = True
    except ValueError:
        py_valid = False
    assert py_valid == valid and (js == {}) == valid, js


def test_the_config_yml_written_is_read_as_built(tmp_path):
    cases = [{**VALID},
             {**VALID, 'project.name': 'Finse: winter', 'outputs.variables': ['t', 'SW'],
              'outputs.exports': ['fsm'], 'climate.<source>.plevels': [600, 700, 850],
              'sampling.toposub.clustering_features': {'x': 1, 'y': 1, 'elevation': 2.5},
              'toposcale.LW_terrain_contribution': True, 'toposcale.LW_terrain_temperature': 'fixed',
              'toposcale.wind_downscaling.surface_blend': 'surface_effect',
              'toposcale.surface_effect.method': 'dreamit', 'project.verbose': 'debug',
              'project.parallelization.setting.multicore.CPU_cores': 8, 'project.extent': [60.8, 60.4, 7.1, 7.7],
              'dem.path': '/data/dem folder/', 'project.authors': ['A. B', 'yes'], 'climate.<source>.product': 'no',
              'toposcale.physics_checks': 'error', 'toposcale.SW_terrain_albedo': 0.3},
             {**VALID, 'sampling.method': 'points', 'sampling.points.csv_file': 'pts.csv',
              'sampling.points.name_column': 'id', 'sampling.toposub.n_clusters': None,
              'toposcale.solar_constant': 1360.8, 'project.climate': 'era5', 'outputs.variables': 'all'}]
    texts = node([{'kind': 'yaml', 'values': v} for v in cases], tmp_path)
    for values, res in zip(cases, texts):
        text = res['ok']
        cfg, messages = cs.load_config(yaml.safe_load(text))
        assert messages == [], (messages, text)
        for key, value in values.items():
            if value is None:
                continue
            got = cs._get(cfg, key.replace(cs.CLIMATE, 'climate.era5'))
            assert str(got) == str(value) if key.startswith('project.st') or key == 'project.end' else got == value, \
                (key, got, value, text)
        # only the keys that differ from their defaults (and the required ones) are written
        assert ('climate:' in text) == any(k.startswith('climate.') for k in values)
        assert 'interpolation_method' not in text
