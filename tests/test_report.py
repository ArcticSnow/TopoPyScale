"""
The report of a project (topo_report.py, mp.report(), topopyscale report): written by mp.run() from any step on,
its data decode to the values of the outputs, and its size is bounded.
"""
import base64
import contextlib
import io
import json
import re

import numpy as np
import pandas as pd
import pytest
import xarray as xr

import synthetic_era5 as syn
from TopoPyScale import cli
from TopoPyScale import topo_report as trp

pytest.importorskip('rasterio')
pytest.importorskip('sklearn')


def quiet(fun, *args, **kwargs):
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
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


def payload(path):
    """The data embedded in a report."""
    text = path.read_text(encoding='utf-8')
    m = re.search(r'<script type="application/json" id="data">(.*?)</script>', text, re.S)
    assert m, 'no data block'
    return json.loads(m.group(1))


def dequantize(q, shape):
    a = np.frombuffer(base64.b64decode(q['data']), dtype='<i2').reshape(shape).astype(float)
    return np.where(a == -32768, np.nan, a * q['scale'] + q['offset'])


def test_run_writes_a_report_whose_data_are_the_outputs(project):
    root, cfg = project
    mp = new(cfg)
    quiet(mp.run)
    path = root / 'outputs' / 'report.html'
    assert path.is_file()
    d = payload(path)
    assert d['project']['start'] == str(pd.Timestamp(cfg['project']['start']).date())
    assert [r['state'] for r in d['status']] == ['up to date'] * 4
    assert len(d['points']['name']) == 4 and d['points']['weighted']
    assert abs(sum(d['points']['area']) - 100) < 1e-6
    # the map: one cluster per DEM cell, as in ds_param
    m = d['map']
    labels = np.frombuffer(base64.b64decode(m['labels']), dtype='<i4').reshape(m['height'], m['width'])
    assert set(np.unique(labels)) <= set(range(4)) and m['view'][0] <= m['extent'][0]
    # maps over time: daily means of the store for every point (few enough), and the area-weighted domain mean;
    # no subset of finer series is needed
    down = xr.open_zarr(root / 'outputs' / 'downscaled' / 'down.zarr').load()
    s = d['frames']
    assert s['agg'] == 'day' and len(s['times']) == 2 and d['series'] is None
    t = next(v for v in s['vars'] if v['key'] == 't')
    daily = (down.t - 273.15).resample(time='1D').mean().transpose('point_name', 'time').values
    np.testing.assert_allclose(dequantize(t, daily.shape), daily, atol=1e-3 * np.ptp(daily) + 1e-6)
    w = np.array(d['points']['area']) / 100
    np.testing.assert_allclose(t['domain'], (daily * w[:, None]).sum(0), atol=1e-3)
    tp = next(v for v in s['vars'] if v['key'] == 'tp')
    assert tp['how'] == 'sum'
    stat = next(x for x in d['stats'] if x['key'] == 'tp')
    np.testing.assert_allclose(stat['values'], down.tp.sum('time').values, rtol=1e-3)
    # diurnal cycle: the mean of each point at each hour of the day (one month: not by month)
    di = d['diurnal']
    assert not di['by_month'] and di['hours'] == list(range(24))
    t = next(v for v in di['vars'] if v['key'] == 't')
    hourly = (down.t - 273.15).groupby('time.hour').mean().transpose('point_name', 'hour').values
    np.testing.assert_allclose(dequantize(t, hourly.shape), hourly, atol=1e-3 * np.ptp(hourly) + 1e-6)
    np.testing.assert_allclose(t['domain'], (hourly * w[:, None]).sum(0), atol=1e-3)
    # nothing in the data can close the script block
    assert '</script' not in path.read_text().split('id="data">')[1].split('</script>')[0]


def test_report_before_the_downscaling_and_without_outputs(project):
    root, cfg = project
    quiet(new(cfg).run, until='sampling')
    d = payload(root / 'outputs' / 'report.html')
    assert d['map'] is not None and len(d['points']['name']) == 4
    assert d['series'] is None and {x['key'] for x in d['stats']} >= {'elevation', 'slope'}
    # a project not run yet: the configuration only
    empty = new(cfg, **{'outputs.directory': 'outputs_empty'})
    d = payload(quiet(empty.report))
    assert d['map'] is None and d['points'] is None and [r['state'] for r in d['status']][0] == 'missing'


def test_size_is_bounded_and_points_can_be_asked(project):
    root, cfg = project
    mp = new(cfg, **{'outputs.report': False})
    quiet(mp.run)
    assert not (root / 'outputs' / 'report.html').exists()
    names = list(mp.points.point_name.astype(str))
    # no room for the maps over time: the series of the point asked for only
    d = payload(quiet(mp.report, path=root / 'small.html', points=[names[2]], max_values=10))
    assert d['frames'] is None and d['diurnal'] is None and d['series']['points'] == [2]
    # room for weekly maps (one week here, 4 points x 7 variables) but not daily ones
    d = payload(quiet(mp.report, path=root / 'weekly.html', max_values=40))
    assert d['frames']['agg'] == 'week' and len(d['frames']['times']) == 1
    # a subset spread over the elevations: the lowest and the highest
    pts = pd.DataFrame({'elevation': [1500., 1800., 1600., 1400.]}, index=list('abcd'))
    assert list(trp._choose(pts, 2, [])) == [1, 3] and list(trp._choose(pts, 2, ['c'])) == [2, 3]


def test_aggregation_steps():
    assert trp.aggregation('2020-01-01', '2020-12-31')[1] == 'day'
    assert trp.aggregation('2000-01-01', '2010-12-31')[1] == 'week'
    assert trp.aggregation('1980-01-01', '2020-12-31')[1] == 'month'
    times = pd.date_range('2020-01-01', periods=72, freq='1h')
    starts, periods = trp._bins(times, '1D')
    assert list(starts) == [0, 24, 48]
    block = np.vstack([np.arange(72.), np.r_[np.full(24, np.nan), np.ones(48)]])
    mean, _, _ = trp._aggregate(block, starts, 'mean')
    np.testing.assert_allclose(mean[0], [11.5, 35.5, 59.5])
    assert np.isnan(mean[1, 0]) and mean[1, 1] == 1
    total, _, _ = trp._aggregate(block, starts, 'sum')
    assert total[1, 2] == 24


def test_quantized_round_trip():
    a = np.array([[-5.5, 0., np.nan], [12.25, 3., 7.]])
    np.testing.assert_allclose(dequantize(trp._quantized(a), a.shape), a, atol=18 / 64000)


def test_command(project):
    root, cfg = project
    quiet(new(cfg).run, until='horizons')
    import yaml
    (root / 'config.yml').write_text(yaml.safe_dump(json.loads(json.dumps(cfg, default=str))))
    out = io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(io.StringIO()):
        code = cli.main(['report', str(root / 'config.yml'), '-o', str(root / 'r.html')])
    assert code == 0 and (root / 'r.html').is_file() and 'open it in a browser' in out.getvalue()


def case_day(i):
    return (pd.Timestamp('2020-06-18') + pd.Timedelta(days=i)).date()


def test_page_runs_in_a_browser(project):
    """The page draws its map, charts and tables without a script error (needs playwright and a browser)."""
    pytest.importorskip('playwright')
    import shutil
    from playwright.sync_api import sync_playwright, Error
    root, cfg = project
    quiet(new(cfg).run)
    browser = shutil.which('google-chrome') or shutil.which('chromium') or shutil.which('chromium-browser')
    errors = []
    try:
        with sync_playwright() as p:
            b = p.chromium.launch(executable_path=browser, args=['--no-sandbox']) if browser else p.chromium.launch()
            for scheme in ['light', 'dark']:
                page = b.new_page(color_scheme=scheme)
                page.on('pageerror', lambda e: errors.append(str(e)))
                page.on('console', lambda m: errors.append(m.text) if m.type == 'error' else None)
                page.goto((root / 'outputs' / 'report.html').as_uri())
                assert page.locator('#charts svg').count() >= 5
                assert page.locator('#points-table tbody tr').count() == 4
                page.locator('#points-table tbody tr').nth(1).click()
                assert page.locator('#point-title').text_content().startswith('Point ')
                page.select_option('#stat', index=1)
                # a terrain parameter has no time: the map stays on the period
                assert page.locator('#mode-date').is_disabled()
                page.locator('#charts svg').first.scroll_into_view_if_needed()
                box = page.locator('#charts svg').first.bounding_box()
                page.mouse.move(box['x'] + box['width'] / 2, box['y'] + 50)
                assert page.locator('#charts .tooltip').first.is_visible()
                # a click on a chart: the map of that variable on that date
                page.mouse.click(box['x'] + box['width'] * 0.9, box['y'] + 50)
                assert page.locator('#mode-date').get_attribute('aria-pressed') == 'true'
                assert page.locator('#frame-label').text_content() == str(case_day(1))
                page.locator('#frame').fill('0')
                assert page.locator('#frame-label').text_content() == str(case_day(0))
                # the diurnal cycle: charts by hour
                page.click('#mode-hour')
                page.locator('#dhour').fill('5')
                assert page.locator('#hour-label').text_content() == '05:00 UTC'
                assert 'mean at each hour' in page.locator('#charts figcaption').first.text_content()
                page.click('#mode-period')
                assert page.locator('#date-controls').is_hidden() and page.locator('#hour-controls').is_hidden()
            b.close()
    except Error as e:
        pytest.skip(f'no browser: {e}')
    assert not errors
