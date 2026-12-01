"""
What the configuration tools show of the keys of config.yml: the interactive `topopyscale init` (config_wizard.py)
and the config builder of the documentation (doc/make_config_builder.py). Everything comes from the code, so the
tools cannot drift from it:

- the default, types, allowed values and bounds of each key: config_schema.SCHEMA,
- its help: the comment of the key in config_reference.yml (the example of the documentation),
- its group (GROUPS), and when it applies (WHEN: n_clusters with toposub, the MicroMet weights with liston_elder...),
- the variables, exports and dependency table: variables.py and topo_export.EXPORT_VARIABLES.

S. Filhol, J. Fiddes and contributors
"""
import re

import yaml

from TopoPyScale import config_check
from TopoPyScale import config_schema as cs

CPU_CORES = 'project.parallelization.setting.multicore.CPU_cores'
# keys asked first (in this order), then the advanced groups
ESSENTIAL = [
    ('Project', ['project.name', 'project.start', 'project.end', 'dem.file', 'dem.epsg', CPU_CORES]),
    ('Sampling', ['sampling.method', 'sampling.toposub.n_clusters', 'sampling.points.csv_file',
                  'sampling.points.name_column']),
    ('Outputs', ['outputs.variables', 'outputs.exports']),
]
ADVANCED = [
    ('Climate data (ERA5)', ['project.climate', 'project.extent', 'climate.']),
    ('Clustering', ['sampling.toposub.']),
    ('Radiation', ['toposcale.LW_', 'toposcale.SW_', 'toposcale.diffuse_model', 'toposcale.direct_diffuse',
                   'toposcale.solar_', 'toposcale.save_solar_geometry', 'dem.solar_position_method']),
    ('Wind', ['toposcale.wind_downscaling.']),
    ('Surface effect (inversions, cold-air pools)', ['toposcale.surface_effect.']),
    ('Precipitation phase (snowfall, rainfall)', ['toposcale.precip_phase.']),
    ('Downscaling', ['toposcale.', 'dem.horizon_increments']),
    ('Files and messages', ['project.', 'dem.', 'outputs.', 'clean_up.', 'sampling.']),
]
TOPOSUB = ('toposub', 'cluster', 'clusters')
# a key applies only when another key has one of the values given
WHEN = {
    'sampling.toposub.': ('sampling.method', TOPOSUB),
    'sampling.points.': ('sampling.method', ('points', 'point')),
    'sampling.toposub.fuzzy_exponent': ('sampling.toposub.mapping', ('fuzzy',)),
    'sampling.toposub.fuzzy_neighbours': ('sampling.toposub.mapping', ('fuzzy',)),
    'toposcale.wind_downscaling.slope_weight': ('toposcale.wind_downscaling.terrain', ('liston_elder',)),
    'toposcale.wind_downscaling.curvature_weight': ('toposcale.wind_downscaling.terrain', ('liston_elder',)),
    'toposcale.wind_downscaling.curvature_length': ('toposcale.wind_downscaling.terrain', ('liston_elder',)),
    'toposcale.surface_effect.coefficients': ('toposcale.surface_effect.method', ('redcapp', 'dreamit')),
    'toposcale.surface_effect.context_dem': ('toposcale.surface_effect.method', ('redcapp', 'dreamit')),
    'toposcale.surface_effect.dewpoint': ('toposcale.surface_effect.method', ('redcapp', 'dreamit')),
    'toposcale.surface_effect.lw_consistent': ('toposcale.surface_effect.method', ('redcapp', 'dreamit')),
    'toposcale.surface_effect.allow_partial_window': ('toposcale.surface_effect.method', ('redcapp', 'dreamit')),
    'toposcale.LW_terrain_temperature': ('toposcale.LW_terrain_contribution', (True,)),
    'toposcale.precip_phase.t_snow': ('toposcale.precip_phase.method', ('wet_bulb', 'air_temperature')),
    'toposcale.precip_phase.t_rain': ('toposcale.precip_phase.method', ('wet_bulb', 'air_temperature')),
    'toposcale.precip_phase.t_air_max': ('toposcale.precip_phase.method', ('wet_bulb',)),
    f'{cs.CLIMATE}.gdex_root': (f'{cs.CLIMATE}.data_repository', ('gdex',)),
    f'{cs.CLIMATE}.google_root': (f'{cs.CLIMATE}.data_repository', ('google',)),
    f'{cs.CLIMATE}.cds_download_format': (f'{cs.CLIMATE}.data_repository', ('cds',)),
}
_SEPARATOR = re.compile(r'^\s*#\s*[.\-=_]{5,}\s*$')
_LINE = re.compile(r'^(?P<indent>\s*)(?P<key>[A-Za-z_][\w]*):(?P<value>[^#]*?)\s*(#\s?(?P<comment>.*))?$')


def key_help():
    """
    Help of each key: its comment in config_reference.yml, else the comment lines above it (a block of comment lines
    applies to the keys after it, until a blank line).
    """
    out, stack, pending, after_comment = {}, [], [], False
    with open(config_check.REFERENCE) as f:
        lines = f.read().splitlines()
    for line in lines:
        if not line.strip():
            pending, after_comment = [], False
            continue
        if _SEPARATOR.match(line):
            continue
        if line.lstrip().startswith('#'):
            if not after_comment:
                pending = []
            pending.append(line.strip().lstrip('#').strip())
            after_comment = True
            continue
        direct, after_comment = after_comment, False
        if line.lstrip().startswith('-'):
            continue
        m = _LINE.match(line)
        if not m:
            continue
        indent = len(m['indent'])
        while stack and stack[-1][0] >= indent:
            stack.pop()
        stack.append((indent, m['key']))
        key = '.'.join(k for _, k in stack)
        block = ' '.join(pending).strip()
        text = (m['comment'] or '').strip()
        if not text:
            text = block
        elif direct and block:       # a comment block just above a key with its own comment: both
            text = f'{block.rstrip(".")}. {text}'
        if text:
            out[key.replace('climate.era5.', f'{cs.CLIMATE}.', 1)] = text
    return out


def _match(key, prefix):
    return key == prefix or (prefix.endswith(('.', '_')) and key.startswith(prefix))


def group_of(key):
    """Title of the group of a key, whether it is one of the essential keys, and its rank in the group."""
    for title, keys in ESSENTIAL:
        if key in keys:
            return title, True, keys.index(key)
    for title, prefixes in ADVANCED:
        for i, prefix in enumerate(prefixes):
            if _match(key, prefix):
                return title, False, i
    return 'Other', False, 0


def condition(key):
    """(key, values) when a key applies only for some values of another, else None."""
    if key in WHEN:
        return WHEN[key]
    for prefix, cond in WHEN.items():
        if prefix.endswith('.') and key.startswith(prefix):
            return cond
    return None


def applies(key, values):
    """Whether a key applies, given the values of the others (dotted keys, defaults for those not given)."""
    cond = condition(key)
    if cond is None:
        return True
    other, allowed = cond
    value = values.get(other, cs.SCHEMA[other].default if other in cs.SCHEMA else None)
    if isinstance(value, str):
        value = value.lower()
    return value in allowed


def _required(spec):
    if callable(spec.required):
        return {'_toposub': 'toposub', '_points': 'points'}.get(spec.required.__name__, 'conditional')
    return bool(spec.required)


def _types(spec):
    names = {int: 'int', float: 'float', bool: 'bool', str: 'str', list: 'list', tuple: 'list', dict: 'dict'}
    out = []
    for t in spec.types:
        name = names.get(t, 'path' if t.__name__ == 'Path' else 'date' if 'date' in t.__name__ else None)
        if name and name not in out:
            out.append(name)
    return out


def keys():
    """
    Every key of the schema, in the order of the tools: essential keys, then the advanced groups.

    Returns:
        list of dict: key, group, essential, default, types, choices, minimum, maximum, required (True, False,
            'toposub' or 'points'), when ([key, [values]] or None), help
    """
    helps = key_help()
    order = [k for _, ks in ESSENTIAL for k in ks] + [k for k in cs.SCHEMA if k not in
                                                      {x for _, ks in ESSENTIAL for x in ks}]
    titles = [t for t, _ in ESSENTIAL] + [t for t, _ in ADVANCED] + ['Other']
    rows, ranks = [], {}
    for key in order:
        spec = cs.SCHEMA[key]
        group, essential, ranks[key] = group_of(key)
        cond = condition(key)
        rows.append({'key': key, 'group': group, 'essential': essential, 'default': _jsonable(spec.default),
                     'types': _types(spec), 'choices': list(spec.choices), 'minimum': spec.minimum,
                     'maximum': spec.maximum, 'required': _required(spec),
                     'when': [cond[0], list(cond[1])] if cond else None, 'help': helps.get(key, '')})
    rows.sort(key=lambda r: (titles.index(r['group']), ranks[r['key']], order.index(r['key'])))
    return rows


def _jsonable(value):
    if isinstance(value, tuple):
        return list(value)
    if isinstance(value, dict):
        return {k: _jsonable(v) for k, v in value.items()}
    return value


def variables_data():
    """The dependency table of variables.py and the variables each export reads, as JSON data."""
    from dataclasses import asdict
    from TopoPyScale import topo_export as te
    from TopoPyScale import topo_scale_zarr as tz
    from TopoPyScale import variables as tv
    names = {v: (tz.VAR_ATTRS.get(v) or {}).get('long_name', '') for v in tv.KNOWN}
    names['tp'] = 'Precipitation over the time step'
    return {'outputs': tv.OUTPUTS, 'known': tv.KNOWN, 'names': names, 'shortwave': list(tv.SHORTWAVE),
            'longwave': list(tv.LONGWAVE), 'surface_diagnostics': list(tv.SURFACE_DIAGNOSTICS),
            'plev': tv.PLEV, 'surf': tv.SURF,
            'rules': {k: {f: list(v) if isinstance(v, tuple) else v for f, v in asdict(r).items()}
                      for k, r in tv.RULES.items()},
            'surface_rule': {f: list(v) if isinstance(v, tuple) else v for f, v in asdict(tv._SURFACE).items()},
            'exports': {name: {'variables': list(te.EXPORT_VARIABLES.get(name, ())), 'help': te.EXPORTS[name][1]}
                        for name in te.EXPORTS}}


def ui_data():
    """The data of the config builder: keys, groups, variables, exports, source of the climate keys."""
    from TopoPyScale import __version__
    return {'version': __version__, 'climate_placeholder': cs.CLIMATE, 'cpu_cores_alias': 'project.cpu_cores',
            'groups': [t for t, _ in ESSENTIAL] + [t for t, _ in ADVANCED],
            'essential_groups': [t for t, _ in ESSENTIAL], 'schema_order': list(cs.SCHEMA), 'keys': keys(),
            'variables': variables_data()}


# ---------------------------------------------------------------------------------------------- writing config.yml
def config_yaml(values, header=None, comments=True):
    """
    A config.yml from dotted keys and values, in the order of the schema, each key with its help as a comment.

    Args:
        values (dict): dotted keys (climate.<source>.* written as climate.era5.*) -> value
        header (str): comment lines at the top
        comments (bool): write the help of each key

    Returns:
        str
    """
    helps = key_help() if comments else {}
    order = {k.replace(cs.CLIMATE, 'climate.era5'): i for i, k in enumerate(cs.SCHEMA)}
    tree = {}
    for key in sorted(values, key=lambda k: (order.get(k, 10 ** 6), k)):
        node = tree
        parts = key.split('.')
        for part in parts[:-1]:
            node = node.setdefault(part, {})
        node[parts[-1]] = (key, values[key])
    lines = [f'# {line}' if line else '#' for line in (header or '').splitlines()]

    def emit(node, depth):
        for name, item in node.items():
            if isinstance(item, dict):
                if depth == 0 and lines:
                    lines.append('')
                lines.append('  ' * depth + f'{name}:')
                emit(item, depth + 1)
                continue
            key, value = item
            text = yaml.safe_dump(value, default_flow_style=True, width=10 ** 6).strip()
            if text.endswith('...'):
                text = text[:-3].strip()
            line = '  ' * depth + f'{name}: {text}'
            note = helps.get(key.replace('climate.era5.', f'{cs.CLIMATE}.', 1))
            lines.append(f'{line:<40} # {note}' if note else line)

    emit(tree, 0)
    return '\n'.join(lines) + '\n'
