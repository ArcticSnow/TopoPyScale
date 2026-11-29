"""
Interactive `topopyscale init`: asks the keys of a new project one by one in the terminal, checks each answer as it
is given, shows what the target variables take, offers the advanced options by group, and writes a short config.yml
(the keys that differ from their defaults, each with its help as a comment). It needs nothing but a terminal, so it
works over SSH on a server as on a laptop.

    topopyscale init my_project            # asks for what is not given on the command line
    topopyscale init my_project -i         # also when everything is given, with the advanced options

The keys, their help, groups and defaults come from config_schema.SCHEMA and config_reference.yml (config_ui.py).

S. Filhol, J. Fiddes and contributors
"""
import datetime
import os
import re
import shutil
from pathlib import Path

import pandas as pd
import yaml

from TopoPyScale import config_schema as cs
from TopoPyScale import config_ui as ui

HELP = '?'


class Wizard:
    """
    The questions of a new project.

    Args:
        folder (Path): project folder
        ask (callable): reads an answer to a prompt (input)
        say (callable): writes a line (print)
        given (dict): values already given (dotted keys), asked with these as defaults
        advanced (bool): go through the advanced options without asking first (None: ask)
    """

    def __init__(self, folder, ask=input, say=print, given=None, advanced=None):
        self.folder = Path(folder)
        self.ask, self.say = ask, say
        self.values = {k: v for k, v in (given or {}).items() if v is not None}
        self.advanced = advanced
        self.rows = {r['key']: r for r in ui.keys()}

    # ------------------------------------------------------------------ one key
    def default(self, key):
        if key in self.values:
            return self.values[key]
        return cs.SCHEMA.get(_schema_key(key), cs.Key()).default

    def question(self, key, label=None, default=None, check=None, parse=None, show_help=True):
        """Ask one key until the answer is valid; Enter keeps the default. Returns the value."""
        row = self.rows.get(_schema_key(key), {})
        default = self.default(key) if default is None else default
        if show_help and row.get('help'):
            self.say(f'  {row["help"]}')
        if row.get('choices'):
            self.say(f'  one of: {", ".join(row["choices"])}')
        while True:
            shown = '' if default is None else _show(default)
            answer = self.ask(f'{label or key} [{shown}]: ').strip()
            if answer == HELP:
                self.say(f'  {key}: {row.get("help") or "no help"}')
                continue
            if answer == '':
                if default is None and row.get('required') is True:
                    self.say('  a value is needed')
                    continue
                value = default
            else:
                try:
                    value = (parse or self.parse)(key, answer)
                except ValueError as e:
                    self.say(f'  {e}')
                    continue
            problems = self.problems(key, value) + (check(value) if check and value is not None else [])
            if problems:
                for p in problems:
                    self.say(f'  {p}')
                continue
            if value is not None or key in self.values:
                self.values[key] = value
            return value

    def parse(self, key, text):
        """An answer as a value of the key: YAML for numbers, lists, dictionaries and booleans, text otherwise."""
        spec = cs.SCHEMA.get(_schema_key(key), cs.Key())
        if text.lower() in ('none', 'null', '~') and spec.default is None:
            return None
        if not spec.types or spec.types == (str,) or spec.types == cs.PATH:
            return text
        if list in spec.types and not text.startswith(('[', '{')) and (',' in text or ' ' in text.strip()):
            return [_scalar(t) for t in re.split(r'[,\s]+', text.strip()) if t]
        try:
            value = yaml.safe_load(text)
        except yaml.YAMLError as e:
            raise ValueError(f'not understood ({e.problem})')
        if isinstance(value, (datetime.date, datetime.datetime)) and datetime.date not in spec.types:
            return text
        if str in spec.types and not isinstance(value, tuple(t for t in spec.types if t is not str)):
            return text            # e.g. surface_blend: surface_effect, LW_terrain_temperature: air
        return value

    def problems(self, key, value):
        spec = cs.SCHEMA.get(_schema_key(key))
        if value is None or spec is None:
            return []
        if key == 'outputs.variables':
            return cs._check_variables(value)
        if key == 'outputs.exports':
            return cs._check_exports(value)
        return cs._check_value(key, value, spec)

    # ------------------------------------------------------------------ the questions
    def run(self):
        """Ask the questions, write config.yml. Returns its path."""
        from TopoPyScale import __version__
        self.say(f'New TopoPyScale {__version__} project in {self.folder.resolve()}')
        self.say(f'Press Enter to keep the value in brackets, type {HELP} for the help of a key.')
        self.project()
        self.sampling()
        self.outputs()
        self.show_needs()
        if self.advanced is None:
            self.advanced = self.yes('Change advanced options (climate data, radiation, wind, surface effect...)?')
        if self.advanced:
            for title, _ in ui.ADVANCED:
                self.group(title)
        self.fix_problems()
        return self.write()

    def section(self, title):
        self.say('')
        self.say(f'== {title}')

    def yes(self, text, default=False):
        while True:
            answer = self.ask(f'{text} [{"Y/n" if default else "y/N"}]: ').strip().lower()
            if answer == '':
                return default
            if answer in ('y', 'yes', 'n', 'no'):
                return answer.startswith('y')
            self.say('  y or n')

    def project(self):
        self.section('Project')
        self.question('project.name', 'name', default=self.values.get('project.name') or self.folder.resolve().name)
        dem_dir = self.folder / 'inputs' / 'dem'
        dem = self.question('dem.file', 'DEM (GeoTIFF; a path, copied to inputs/dem/)',
                            check=lambda v: _exists(v, dem_dir))
        self.values['dem.file'] = self.copy_in(dem, dem_dir)
        epsg = _epsg_of(dem_dir / self.values['dem.file'])
        self.question('dem.epsg', 'EPSG code of the DEM', default=self.values.get('dem.epsg') or epsg)
        start = self.question('project.start', 'first day (YYYY-MM-DD)', check=_date)
        self.question('project.end', 'last day (YYYY-MM-DD)',
                      check=lambda v: _date(v) or ([] if pd.Timestamp(str(v)) >= pd.Timestamp(str(start))
                                                   else ['the last day is before the first']))
        self.question(ui.CPU_CORES, 'CPU cores', default=self.values.get(ui.CPU_CORES) or (os.cpu_count() or 1))

    def sampling(self):
        self.section('Sampling')
        method = self.question('sampling.method', 'method')
        if str(method).lower() in ui.TOPOSUB:
            self.question('sampling.toposub.n_clusters', 'number of clusters',
                          default=self.values.get('sampling.toposub.n_clusters') or 50)
        elif str(method).lower() in ('points', 'point'):
            dem_dir = self.folder / 'inputs' / 'dem'
            csv = self.question('sampling.points.csv_file', 'csv of the points (columns x, y in the DEM projection)',
                                check=lambda v: _exists(v, dem_dir))
            self.values['sampling.points.csv_file'] = self.copy_in(csv, dem_dir)
            columns = list(pd.read_csv(dem_dir / self.values['sampling.points.csv_file'], nrows=0).columns)
            self.say(f'  columns: {", ".join(columns)}')
            self.question('sampling.points.name_column', 'column of the point names',
                          default=self.values.get('sampling.points.name_column')
                          or next((c for c in columns if c.lower() in ('name', 'point_name', 'id')), None),
                          check=lambda v: [] if v in columns else [f'{v} is not a column ({", ".join(columns)})'])

    def outputs(self):
        from TopoPyScale import topo_export as te
        from TopoPyScale import variables as tv
        self.section('Outputs')
        self.say(f'  variables: {", ".join(tv.KNOWN)}')
        self.question('outputs.variables', 'target variables (all, or a list such as t, tp, SW)', show_help=False,
                      parse=lambda k, t: 'all' if t.strip().lower() == 'all' else
                      [v for v in re.split(r'[,\s\[\]]+', t) if v])
        self.say('  exports:')
        for name, (_, text) in te.EXPORTS.items():
            self.say(f'    {name:10s} {text}')
        self.question('outputs.exports', 'exports (none, or a list such as netcdf, fsm)', show_help=False,
                      parse=lambda k, t: [] if t.strip().lower() in ('none', '[]') else
                      [v for v in re.split(r'[,\s\[\]]+', t) if v])

    def show_needs(self):
        from TopoPyScale import variables as tv
        try:
            needs = tv.from_config(cs.complete(self.config()))
        except ValueError as e:
            self.say(f'  {e}')
            return
        self.say('  what they take:')
        for line in needs.describe():
            self.say(f'    {line}')

    def group(self, title):
        keys = [r['key'] for r in ui.keys() if r['group'] == title and not r['essential']]
        n = sum(ui.applies(k, self.flat_values()) for k in keys)
        if not n or not self.yes(f'{title}: change any of its {n} options?'):
            return
        self.section(title)
        for key in keys:
            if ui.applies(key, self.flat_values()):     # an answer can make the next keys relevant, or not
                self.question(key.replace(cs.CLIMATE, f'climate.{self.source()}'))

    # ------------------------------------------------------------------ checks and output
    def source(self):
        return str(self.values.get('project.climate') or cs.SCHEMA['project.climate'].default)

    def flat_values(self):
        """Values given, with the climate keys of the selected source as climate.<source> keys."""
        prefix = f'climate.{self.source()}.'
        return {(k.replace(prefix, f'{cs.CLIMATE}.', 1) if k.startswith(prefix) else k): v
                for k, v in self.values.items()}

    def config(self):
        """The configuration of the answers, as a dictionary."""
        cfg = {}
        for key, value in self.values.items():
            cs._set(cfg, key.replace(cs.CLIMATE, f'climate.{self.source()}'), value)
        cs._set(cfg, 'project.directory', str(self.folder.resolve()))
        return cfg

    def fix_problems(self, rounds=5):
        """Check the whole configuration (keys depending on each other); ask again the keys of a problem."""
        for _ in range(rounds):
            try:
                cs.load_config(self.config())
                return
            except cs.ConfigError as e:
                lines = [line.strip(' -') for line in str(e).splitlines()[1:]]
            self.say('')
            for line in lines:
                self.say(f'  {line}')
            keys = [k for k in self._keys_in(lines)]
            if not keys:
                raise cs.ConfigError('\n'.join(lines))
            for key in keys:
                self.question(key)
        cs.load_config(self.config())

    def _keys_in(self, lines):
        """Keys of the problems: the key a problem is about, and the keys of its section it names."""
        known = list(cs._keys_for(self.config()))
        out = []
        for line in lines:
            key = line.split(':', 1)[0].strip()
            if key not in known:
                continue
            section = key.rsplit('.', 1)[0]
            named = [k for k in known if k != key and k.rsplit('.', 1)[0] == section
                     and re.search(rf'\b{re.escape(k.rsplit(".", 1)[1])}\b', line)]
            for k in [key] + named:
                if k not in out:
                    out.append(k)
        return out

    def changed(self):
        """The answers that differ from the defaults, and the required keys."""
        out = {}
        for key, value in self.values.items():
            schema_key = key if key in cs.SCHEMA else re.sub(r'^climate\.[^.]+\.', f'{cs.CLIMATE}.', key)
            spec = cs.SCHEMA.get(schema_key)
            if spec is None or spec.required is True or value != spec.default:
                out[key] = value
        return out

    def write(self):
        from TopoPyScale import __version__
        path = self.folder / 'config.yml'
        header = (f'TopoPyScale {__version__} project, written by topopyscale init. Every key not given here takes '
                  f'its default; all keys, defaults and options:\n{ui_docs()}')
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(ui.config_yaml(self.changed(), header=header))
        cs.load_config(path, {'project.directory': str(self.folder.resolve())})     # the file written is valid
        self.say('')
        self.say(f'{path} written. Next: topopyscale check {path}, then topopyscale run {path}')
        return path

    def copy_in(self, path, folder):
        """A file into the inputs folder of the project (if it is elsewhere); returns its name."""
        path, folder = Path(str(path)).expanduser(), Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        if path.is_file() and path.resolve().parent != folder.resolve():
            shutil.copy2(path, folder / path.name)
            self.say(f'  {path} copied to {folder}')
        return path.name


def _exists(path, folder):
    """[] if a file is there (as given, or in folder), else the problem."""
    return [] if Path(str(path)).expanduser().is_file() or (Path(folder) / str(path)).is_file() else \
        [f'{path} not found']


def _schema_key(key):
    """Key of the schema: climate.<source>.x for the keys of a climate source."""
    if key in cs.SCHEMA:
        return key
    return re.sub(r'^climate\.[^.]+\.', f'{cs.CLIMATE}.', key)


def ui_docs():
    from TopoPyScale.cli import DOCS
    return DOCS


def _epsg_of(dem):
    try:
        import rasterio
        with rasterio.open(dem) as src:
            return src.crs.to_epsg() if src.crs else None
    except Exception:
        return None


def _date(value):
    try:
        pd.Timestamp(str(value))
        return []
    except (ValueError, TypeError):
        return [f'{value} is not a date (YYYY-MM-DD)']


def _scalar(text):
    try:
        value = yaml.safe_load(text)
    except yaml.YAMLError:
        return text
    return value if isinstance(value, (int, float)) and not isinstance(value, bool) else text


def _show(value):
    if isinstance(value, (list, tuple)):
        return ', '.join(map(str, value)) if value else 'none'
    if isinstance(value, dict):
        return yaml.safe_dump(value, default_flow_style=True).strip()
    return str(value)
