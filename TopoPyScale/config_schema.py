"""
The keys of config.yml that TopoPyScale reads, with their default value, type and allowed values, in one table.
load_config() reads a config.yml (or a dictionary), applies overrides, fills the defaults and checks the values, so
that the code reads every key without a default of its own.

    from TopoPyScale.config_schema import load_config
    config, messages = load_config('config.yml', overrides={'sampling.toposub.n_clusters': 30})

S. Filhol, J. Fiddes and contributors
"""
import datetime
import difflib
import re
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import yaml
from munch import DefaultMunch

from TopoPyScale import config_check


class ConfigError(ValueError):
    """Values of config.yml that TopoPyScale cannot use, all listed in the message."""


@dataclass(frozen=True)
class Key:
    """One key: default value, accepted types, allowed values, bounds, and whether it must be given."""
    default: object = None
    types: tuple = ()               # accepted types of a value read from YAML; () accepts any value
    choices: tuple = ()             # allowed strings (compared in lower case)
    minimum: float = None
    maximum: float = None
    required: object = False        # True, or a function of the (merged) config returning True when required


NUMBER = (int, float)
DATE = (datetime.date, datetime.datetime, str)
PATH = (str, Path)
CLIMATE = 'climate.<source>'        # keys of the climate source selected by project.climate (era5, ifs_forecast)


def _toposub(cfg):
    return str(_get(cfg, 'sampling.method') or 'toposub').lower() in ('toposub', 'cluster', 'clusters')


def _points(cfg):
    return str(_get(cfg, 'sampling.method') or '').lower() in ('points', 'point')


# defaults of the options of other modules, kept here so that a module and the config cannot disagree
WIND = {'surface_blend': 0., 'terrain': 'none', 'slope_weight': 0.58, 'curvature_weight': 0.42,
        'curvature_length': 500.}
FEATURES = {'x': 1, 'y': 1, 'elevation': 1, 'slope': 1, 'aspect_cos': 1, 'aspect_sin': 1, 'svf': 1}

SCHEMA = {
    # project
    'project.name': Key(),
    'project.description': Key(),
    'project.authors': Key(),
    'project.date': Key(),
    'project.directory': Key(None, PATH),
    'project.verbose': Key(True, (bool, str)),
    'project.log_file': Key(True, (bool, str)),
    'project.start': Key(types=DATE, required=True),
    'project.end': Key(types=DATE, required=True),
    'project.extent': Key(None, (list, tuple, dict)),
    'project.climate': Key('era5', (str,), choices=('era5', 'ifs_forecast')),
    'project.parallelization.setting.multicore.CPU_cores': Key(1, (int,), minimum=1),
    # climate
    'climate.precip_lapse_rate': Key(False, (bool,)),
    'climate.precip_lapse_rate_max_factor': Key(5., NUMBER, minimum=1),
    f'{CLIMATE}.path': Key('inputs/climate/', PATH),
    f'{CLIMATE}.product': Key('reanalysis', (str,)),
    f'{CLIMATE}.timestep': Key('1h', (str,)),
    f'{CLIMATE}.accumulation_window': Key(None, (str,)),
    f'{CLIMATE}.plevels': Key(None, (list, tuple)),
    f'{CLIMATE}.download_threads': Key(None, (int,), minimum=1),
    f'{CLIMATE}.realtime': Key(False, (bool,)),
    f'{CLIMATE}.data_repository': Key('cds', (str,), choices=('cds', 'gdex', 'google')),
    f'{CLIMATE}.gdex_root': Key(None, PATH),
    f'{CLIMATE}.google_root': Key(None, PATH),
    f'{CLIMATE}.cds_download_format': Key('unarchived', (str,), choices=('unarchived', 'zip')),
    f'{CLIMATE}.output_format': Key('netcdf', (str,)),
    f'{CLIMATE}.zarr_store': Key('ERA5.zarr', (str,)),
    # dem
    'dem.path': Key('inputs/dem/', PATH),
    'dem.file': Key(types=(str,), required=True),
    'dem.epsg': Key(types=(int, str), required=True),
    'dem.horizon_increments': Key(10, NUMBER, minimum=1, maximum=180),
    'dem.solar_position_method': Key('nrel_numpy', (str,)),
    'dem.layers': Key(None, (dict,)),
    # sampling
    'sampling.method': Key('toposub', (str,), choices=('toposub', 'cluster', 'clusters', 'points', 'point', 'grid')),
    'sampling.points.csv_file': Key(None, PATH, required=_points),
    'sampling.points.name_column': Key(None, (str,)),
    'sampling.toposub.clustering_method': Key('minibatchkmean', (str,), choices=('kmean', 'minibatchkmean')),
    'sampling.toposub.n_clusters': Key(None, (int,), minimum=1, required=_toposub),
    'sampling.toposub.random_seed': Key(None, (int,)),
    'sampling.toposub.clustering_features': Key(FEATURES, (dict,)),
    'sampling.toposub.clustering_mask': Key(None, PATH),
    'sampling.toposub.clustering_groups': Key(None, PATH),
    'sampling.toposub.clustering_group_weights': Key(None, PATH),
    'sampling.toposub.mapping': Key('crisp', (str,), choices=('crisp', 'fuzzy')),
    'sampling.toposub.fuzzy_exponent': Key(1.4, NUMBER, minimum=1.01),
    'sampling.toposub.fuzzy_neighbours': Key(8, (int,), minimum=1),
    # toposcale
    'toposcale.interpolation_method': Key('idw', (str,), choices=('idw', 'linear')),
    'toposcale.LW_terrain_contribution': Key(False, (bool,)),
    'toposcale.LW_terrain_temperature': Key('air', (str,) + NUMBER, choices=('air', 'fixed')),
    'toposcale.diffuse_model': Key('isotropic', (str,), choices=('isotropic', 'hay_davies')),
    'toposcale.SW_terrain_albedo': Key(0., NUMBER, minimum=0, maximum=1),
    'toposcale.direct_diffuse': Key('empirical', (str,), choices=('empirical', 'era5')),
    'toposcale.physics_checks': Key(False, (bool, str), choices=('warning', 'error')),
    'toposcale.point_block': Key(100, (int,), minimum=1),
    'toposcale.time_block': Key(None, (int,), minimum=1),
    'toposcale.solar_constant': Key(1361., NUMBER, minimum=0),
    'toposcale.solar_substeps': Key(6, (int,), minimum=1),
    'toposcale.save_solar_geometry': Key(False, (bool,)),
    'toposcale.wind_downscaling.surface_blend': Key(WIND['surface_blend'], NUMBER + (str,), choices=('surface_effect',),
                                                    minimum=0, maximum=1),
    'toposcale.wind_downscaling.terrain': Key(WIND['terrain'], (str,), choices=('none', 'liston_elder', 'helbig')),
    'toposcale.wind_downscaling.slope_weight': Key(WIND['slope_weight'], NUMBER),
    'toposcale.wind_downscaling.curvature_weight': Key(WIND['curvature_weight'], NUMBER),
    'toposcale.wind_downscaling.curvature_length': Key(WIND['curvature_length'], NUMBER, minimum=0),
    'toposcale.surface_effect.method': Key('none', (str,), choices=('none', 'redcapp', 'dreamit')),
    'toposcale.surface_effect.coefficients': Key(None, PATH),
    'toposcale.surface_effect.context_dem': Key(None, PATH),
    'toposcale.surface_effect.dewpoint': Key(True, (bool,)),
    'toposcale.surface_effect.lw_consistent': Key(True, (bool,)),
    'toposcale.surface_effect.allow_partial_window': Key(False, (bool,)),
    'toposcale.surface_effect.diagnostics': Key(False, (bool,)),
    'toposcale.precip_phase.method': Key('none', (str,), choices=('none', 'wet_bulb', 'air_temperature')),
    'toposcale.precip_phase.t_snow': Key(-0.5, NUMBER),
    'toposcale.precip_phase.t_rain': Key(2.5, NUMBER),
    'toposcale.precip_phase.t_air_max': Key(4., NUMBER),
    # outputs
    'outputs.directory': Key('outputs', PATH),
    'outputs.variables': Key('all', (str, list, tuple)),
    'outputs.exports': Key([], (str, list, tuple, dict)),
    'outputs.report': Key(True, (bool,)),
    'outputs.file.clean_outputs': Key(False, (bool,)),
    'outputs.file.clean_FSM': Key(False, (bool,)),
    'outputs.file.df_centroids': Key('df_centroids.pck', (str,)),
    'outputs.file.ds_param': Key('ds_param.nc', (str,)),
    'outputs.file.ds_solar': Key('ds_solar.nc', (str,)),
    'outputs.file.da_horizon': Key('da_horizon.nc', (str,)),
    'outputs.file.zarr_store': Key('down.zarr', (str,)),
    'clean_up.rm_tmp_dirs': Key(False, (bool,)),
}
# shorter spellings, read as the key they stand for
ALIASES = {'project.cpu_cores': 'project.parallelization.setting.multicore.CPU_cores'}
# values that Python code may pass (hooks such as an xarray DataArray): not checked against the YAML types
YAML_TYPES = (str, bool, int, float, list, tuple, dict, datetime.date, Path, type(None))


# pressure levels of ERA5 [hPa]
ERA5_LEVELS = (1, 2, 3, 5, 7, 10, 20, 30, 50, 70, 100, 125, 150, 175, 200, 225, 250, 300, 350, 400, 450, 500, 550, 600,
               650, 700, 750, 775, 800, 825, 850, 875, 900, 925, 950, 975, 1000)


def plevels_for_dem(dem_file, margin_m=500.):
    """
    Default climate.<source>.plevels: the ERA5 levels from 1000 hPa up to the first one above the highest cell of
    the DEM plus a margin, by the standard atmosphere.

    Args:
        dem_file (str): DEM
        margin_m (float): height above the highest cell [m]

    Returns:
        list: levels [hPa], ascending
        float: highest elevation of the DEM [m]
    """
    import numpy as np
    import rasterio
    with rasterio.open(dem_file) as src:
        z = src.read(1, masked=True)
    zmax = float(np.ma.max(z))
    p_top = 1013.25 * (1 - 2.25577e-5 * max(zmax + margin_m, 0.)) ** 5.25588
    top = max([lev for lev in ERA5_LEVELS if lev <= p_top] or [ERA5_LEVELS[0]])
    return [lev for lev in ERA5_LEVELS if lev >= top], zmax


def _get(cfg, key):
    node = cfg
    for part in key.split('.'):
        if not isinstance(node, dict) or part not in node:
            return None
        node = node[part]
    return node


def _set(cfg, key, value):
    parts = key.split('.')
    node = cfg
    for part in parts[:-1]:
        if not isinstance(node.get(part), dict):
            node[part] = {}
        node = node[part]
    node[parts[-1]] = value


def _has(cfg, key):
    node = cfg
    for part in key.split('.'):
        if not isinstance(node, dict) or part not in node:
            return False
        node = node[part]
    return True


def _delete(cfg, key):
    parts = key.split('.')
    node = _get(cfg, '.'.join(parts[:-1])) if len(parts) > 1 else cfg
    if isinstance(node, dict):
        node.pop(parts[-1], None)


def _plain(d):
    """Nested dictionaries as plain dicts (Munch included), lists kept."""
    if isinstance(d, dict):
        return {k: _plain(v) for k, v in d.items()}
    return d


def apply_overrides(cfg, overrides):
    """
    Set values of a configuration in place.

    Args:
        cfg (dict): configuration
        overrides (dict): dotted keys ({'sampling.toposub.n_clusters': 30}) or nested sections
            ({'sampling': {'toposub': {'n_clusters': 30}}}), or both
    """
    for key, value in (overrides or {}).items():
        if isinstance(value, dict) and key not in config_check.DATA_KEYS and _resolve(key) not in config_check.DATA_KEYS:
            apply_overrides(cfg, {f'{key}.{k}': v for k, v in value.items()})
        else:
            _set(cfg, _resolve(key), value)
    return cfg


def flat_overrides(overrides):
    """
    Overrides as dotted keys: {'sampling': {'toposub': {'n_clusters': 30}}} -> {'sampling.toposub.n_clusters': 30}.
    The values of data keys (config_check.DATA_KEYS) are kept whole.
    """
    out = {}
    for key, value in (overrides or {}).items():
        if isinstance(value, dict) and key not in config_check.DATA_KEYS and _resolve(key) not in config_check.DATA_KEYS:
            out.update(flat_overrides({f'{key}.{k}': v for k, v in value.items()}))
        else:
            out[_resolve(key)] = value
    return out


def _resolve(key):
    return ALIASES.get(key, key)


def _keys_for(cfg):
    """SCHEMA with the climate keys of the selected source."""
    source = str(_get(cfg, 'project.climate') or SCHEMA['project.climate'].default)
    return {k.replace(CLIMATE, f'climate.{source}'): v for k, v in SCHEMA.items()}


def _check_value(key, value, spec):
    """Problems of one value, as messages."""
    if value is None or not isinstance(value, YAML_TYPES):
        return []
    if spec.types and not isinstance(value, spec.types):
        names = ' or '.join(t.__name__ for t in spec.types)
        return [f'{key}: {value!r} is a {type(value).__name__}, expected {names}']
    if isinstance(value, bool) and bool not in spec.types and any(t in spec.types for t in NUMBER):
        return [f'{key}: {value!r} is a boolean, expected a number']
    problems = []
    numeric = set(spec.types) & set(NUMBER)
    if spec.choices and isinstance(value, str) and value.lower() not in spec.choices \
            and not (numeric and _number(value) is not None):
        close = difflib.get_close_matches(value.lower(), spec.choices, n=1)
        hint = f' (did you mean {close[0]}?)' if close else ''
        allowed = ', '.join(spec.choices) + (' or a number' if numeric else '')
        problems.append(f'{key}: {value!r} is not one of {allowed}{hint}')
    if isinstance(value, NUMBER) and not isinstance(value, bool):
        if spec.minimum is not None and value < spec.minimum:
            problems.append(f'{key}: {value} is below {spec.minimum}')
        if spec.maximum is not None and value > spec.maximum:
            problems.append(f'{key}: {value} is above {spec.maximum}')
    return problems


def _number(s):
    try:
        return float(s)
    except (TypeError, ValueError):
        return None


def _check(cfg):
    """All problems of a merged configuration."""
    problems = []
    for key, spec in _keys_for(cfg).items():
        value = _get(cfg, key)
        required = spec.required(cfg) if callable(spec.required) else spec.required
        if required and value in (None, '', {}):
            problems.append(f'{key}: required')
            continue
        problems += _check_value(key, value, spec)
    source = str(_get(cfg, 'project.climate'))
    step = _get(cfg, f'climate.{source}.timestep')
    if isinstance(step, str):
        if not re.fullmatch(r'\d+h', step.strip().lower()):
            problems.append(f'climate.{source}.timestep: {step!r} is not a number of hours such as 1h, 3h or 6h')
    dates = {}
    for key in ('project.start', 'project.end'):
        value = _get(cfg, key)
        if value is not None:
            try:
                dates[key] = pd.Timestamp(value)
            except (ValueError, TypeError):
                problems.append(f'{key}: {value!r} is not a date')
    if len(dates) == 2 and dates['project.start'] > dates['project.end']:
        problems.append(f'project.end ({dates["project.end"]:%Y-%m-%d}) is before project.start '
                        f'({dates["project.start"]:%Y-%m-%d})')
    extent = _get(cfg, 'project.extent')
    if isinstance(extent, (list, tuple)) and len(extent) != 4:
        problems.append(f'project.extent: {len(extent)} values, expected [latN, latS, lonW, lonE]')
    store = _get(cfg, 'outputs.file.zarr_store')
    if isinstance(store, str) and not store.endswith('.zarr'):
        problems.append(f'outputs.file.zarr_store: {store!r} must end with .zarr')
    wind = 'toposcale.wind_downscaling'
    terrain, blend = _get(cfg, f'{wind}.terrain'), _get(cfg, f'{wind}.surface_blend')
    if str(terrain).lower() == 'helbig' and not isinstance(blend, str) and not blend:
        problems.append('toposcale.wind_downscaling.terrain: helbig downscales the ERA5 10 m wind of the blend: set '
                        'surface_blend to 1 (the method of Helbig et al. 2017), or to surface_effect')
    phase = 'toposcale.precip_phase'
    t_snow, t_rain = _get(cfg, f'{phase}.t_snow'), _get(cfg, f'{phase}.t_rain')
    if isinstance(t_snow, NUMBER) and isinstance(t_rain, NUMBER) and not t_rain > t_snow:
        problems.append(f'{phase}.t_rain: {t_rain} must be above t_snow ({t_snow})')
    problems += _check_exports(_get(cfg, 'outputs.exports'))
    from TopoPyScale import dem_layers
    t = 'sampling.toposub'
    problems += dem_layers.check(_get(cfg, 'dem.layers'), _get(cfg, f'{t}.clustering_features'),
                                 _get(cfg, f'{t}.clustering_groups'), _get(cfg, f'{t}.clustering_mask'))
    problems += _check_variables(_get(cfg, 'outputs.variables'), _get(cfg, f'{phase}.method'))
    return problems


def _check_variables(value, phase_method='none'):
    from TopoPyScale import variables as tv
    if not isinstance(value, (str, list, tuple)) and value is not None:
        return []
    problems = []
    asked = [v for v in tv.PHASE if v in tv.targets_of(value)]
    if asked and str(phase_method or 'none').lower() == 'none':
        problems.append(f'outputs.variables: {", ".join(asked)} split tp by temperature: set '
                        f'toposcale.precip_phase.method to wet_bulb or air_temperature')
    for name in tv.unknown(value):
        same_case = [k for k in tv.KNOWN if k.lower() == str(name).lower()]
        close = same_case or difflib.get_close_matches(str(name), tv.KNOWN, n=1)
        hint = f' (did you mean {close[0]}?)' if close else ''
        problems.append(f'outputs.variables: {name!r} is not a downscaled variable{hint}. Variables: '
                        f'{", ".join(tv.KNOWN)}, or all')
    return problems


def _check_exports(value):
    from TopoPyScale import topo_export as te
    items = value if isinstance(value, (list, tuple)) else [value]
    exports, problems = [], []
    for item in items:
        try:
            exports += te.parse_exports(item)
        except ValueError as e:
            problems.append(str(e))
    for name, _ in exports:
        if name not in te.EXPORTS:
            close = difflib.get_close_matches(name, te.EXPORTS, n=1)
            hint = f' (did you mean {close[0]}?)' if close else ''
            problems.append(f'outputs.exports: {name!r} is not one of {", ".join(te.EXPORTS)}{hint}')
    return problems


def defaults(source='era5'):
    """Default configuration, as a nested dictionary (keys without a default are left out)."""
    cfg = {}
    for key, spec in SCHEMA.items():
        if spec.default is not None:
            _set(cfg, key.replace(CLIMATE, f'climate.{source}'), _copy(spec.default))
    return cfg


def _copy(v):
    return dict(v) if isinstance(v, dict) else list(v) if isinstance(v, list) else v


def load_config(source, overrides=None):
    """
    Read, complete and check a configuration.

    Args:
        source (str, Path or dict): config.yml, or the configuration as a dictionary
        overrides (dict): values replacing those of the source, as dotted keys or nested sections (see
            apply_overrides)

    Returns:
        Munch: the configuration with the defaults of SCHEMA filled in; keys without a default, and any other
            missing key, read as None
        list: messages about keys TopoPyScale does not read (config_check)

    Raises:
        FileNotFoundError: no such config file
        ConfigError: values TopoPyScale cannot use, all listed
    """
    if isinstance(source, dict):
        raw = _plain(source)
    else:
        if not Path(source).is_file():
            raise FileNotFoundError(f'Config file {source} not found')
        with open(source, 'r') as f:
            raw = yaml.safe_load(f) or {}
    raw = _plain(raw)
    for alias, key in ALIASES.items():
        if _has(raw, alias):
            value = _get(raw, alias)
            if _get(raw, key) not in (None, value):
                raise ConfigError(f'{alias} ({value}) and {key} ({_get(raw, key)}) disagree: give one of them')
            _set(raw, key, value)
            _delete(raw, alias)
    raw = apply_overrides(raw, overrides)
    messages = config_check.check_config(raw)

    cfg = _fill(raw)
    problems = _check(cfg)
    if problems:
        raise ConfigError('config.yml has values TopoPyScale cannot use:\n  - ' + '\n  - '.join(problems))
    return DefaultMunch.fromDict(cfg), messages


def _fill(raw):
    cfg = _plain(raw)
    for key, spec in _keys_for(cfg).items():
        value = _get(cfg, key)
        empty = value is None or (isinstance(value, dict) and not value and dict not in spec.types)
        if empty and spec.default is not None:
            _set(cfg, key, _copy(spec.default))
        elif empty and value is not None:
            _set(cfg, key, None)        # an empty YAML mapping is an empty value
    return cfg


def complete(cfg):
    """
    A configuration with the defaults filled in, without checks: for code and tests building a partial
    configuration by hand.

    Args:
        cfg (dict): configuration, possibly partial

    Returns:
        Munch: the configuration, missing keys read as None
    """
    return DefaultMunch.fromDict(_fill(cfg))
