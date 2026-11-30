"""
Command line of TopoPyScale.

    topopyscale init [FOLDER] [--dem DEM --start DATE --end DATE] [--epsg N] [--clusters N | --points CSV] [-i]
    topopyscale check [CONFIG] [--set KEY=VALUE ...]
    topopyscale status [CONFIG] [--set KEY=VALUE ...]
    topopyscale run [CONFIG] [--until STEP] [--from STEP] [--start DATE] [--end DATE] [--cores N] [--set KEY=VALUE ...]

init asks in the terminal for what is not given (and for everything, with the advanced options, with -i).
CONFIG defaults to ./config.yml. The project folder is the folder of CONFIG, unless project.directory is set. --set takes dotted keys of config.yml, with values read as YAML
(--set sampling.toposub.n_clusters=60 --set outputs.exports=[netcdf,fsm]). The same is available as
python -m TopoPyScale.

S. Filhol, J. Fiddes and contributors
"""
import argparse
import shutil
import sys
from pathlib import Path

import yaml

from TopoPyScale import config_schema

DOCS = 'https://topopyscale.readthedocs.io/en/latest/03_configurationFile/'
STEPS = ('climate', 'dem_param', 'sampling', 'horizons', 'downscaling', 'exports')


def main(argv=None):
    """Entry point of the topopyscale command. Returns the exit code: 0 on success, 2 for an invalid config."""
    parser = _parser()
    args = parser.parse_args(argv)
    if not getattr(args, 'command', None):
        parser.print_help()
        return 1
    try:
        return args.func(args)
    except config_schema.ConfigError as e:
        print(f'{e}', file=sys.stderr)
        return 2
    except FileNotFoundError as e:
        print(f'{e}', file=sys.stderr)
        return 2


def _parser():
    p = argparse.ArgumentParser(prog='topopyscale', description='Topography-based downscaling of climate data.')
    sub = p.add_subparsers(dest='command')

    init = sub.add_parser('init', help='create a project folder with a short config.yml')
    init.add_argument('folder', nargs='?', default='.', help='project folder (default: current folder)')
    init.add_argument('--dem', help='DEM GeoTIFF, copied to inputs/dem/ if it is elsewhere')
    init.add_argument('--epsg', type=int, help='EPSG code of the DEM (default: read from the DEM)')
    init.add_argument('--start', help='first day, e.g. 2020-10-01')
    init.add_argument('--end', help='last day, e.g. 2021-09-30')
    group = init.add_mutually_exclusive_group()
    group.add_argument('--clusters', type=int, help='number of TopoSUB clusters (default 50)')
    group.add_argument('--points', help='csv of points (columns x, y in the DEM projection, and a name column)')
    init.add_argument('--name-column', help='column of point names in --points (default name)')
    init.add_argument('--cores', type=int, help='CPU cores (default 1)')
    init.add_argument('-i', '--interactive', action='store_true',
                      help='ask every key in the terminal, with the advanced options (also when --dem, --start and '
                           '--end are given)')
    init.add_argument('--force', action='store_true', help='overwrite an existing config.yml')
    init.set_defaults(func=_init)

    for name, func, text in [('check', _check, 'check a config.yml and show the state of the outputs'),
                             ('status', _status, 'show which outputs are up to date'),
                             ('run', _run, 'run the project, reusing the outputs that are up to date'),
                             ('report', _report, 'write outputs/report.html: map, series and state of the outputs')]:
        c = sub.add_parser(name, help=text)
        c.add_argument('config', nargs='?', default='config.yml', help='config file (default config.yml)')
        c.add_argument('--set', action='append', default=[], metavar='KEY=VALUE',
                       help='change a value of the config, e.g. sampling.toposub.n_clusters=60 (repeatable)')
        if name == 'run':
            c.add_argument('--until', choices=STEPS, default='exports', help='last step to run (default exports)')
            c.add_argument('--from', dest='rerun_from', choices=STEPS[1:],
                           help='recompute this step and those after it, even if up to date')
            c.add_argument('--start', help='project.start')
            c.add_argument('--end', help='project.end')
            c.add_argument('--cores', type=int, help='project.cpu_cores')
        if name == 'report':
            c.add_argument('--points', nargs='+', metavar='NAME', help='points whose daily series are embedded when the maps over time are coarser')
            c.add_argument('-o', '--output', help='file (default report.html in the outputs folder)')
        c.set_defaults(func=func)
    return p


def overrides_from(args):
    """Overrides of the config from --set, --start, --end and --cores."""
    out = {}
    for item in args.set:
        if '=' not in item:
            raise config_schema.ConfigError(f'--set {item}: expected KEY=VALUE')
        key, value = item.split('=', 1)
        out[key.strip()] = yaml.safe_load(value) if value.strip() else None
    for key, attr in [('project.start', 'start'), ('project.end', 'end'), ('project.cpu_cores', 'cores')]:
        value = getattr(args, attr, None)
        if value is not None:
            out[key] = yaml.safe_load(str(value)) if attr != 'cores' else value
    return out


# ---------------------------------------------------------------------------------------------- init
def _epsg_of(dem):
    try:
        import rasterio
        with rasterio.open(dem) as src:
            return src.crs.to_epsg() if src.crs else None
    except Exception:
        return None


def config_text(dem, epsg, start, end, clusters=50, points=None, name_column='name', cores=1):
    """A short config.yml: the keys without a default, and the ones most projects change."""
    if points:
        sampling = (f'sampling:\n  method: points\n  points:\n    csv_file: {points}           # in inputs/dem/\n'
                    f'    name_column: {name_column}\n')
    else:
        sampling = (f'sampling:\n  method: toposub\n  toposub:\n'
                    f'    n_clusters: {clusters}                     # points the DEM is reduced to\n')
    return (f'# TopoPyScale project. Every key not given here takes its default; all keys, defaults and options:\n'
            f'# {DOCS}\n'
            f'project:\n'
            f'  start: {start}\n'
            f'  end: {end}\n'
            f'  climate: era5                       # fetched by get_era5() into inputs/climate/ERA5.zarr\n'
            f'  cpu_cores: {cores}\n'
            f'\n'
            f'dem:\n'
            f'  file: {dem}                  # in inputs/dem/\n'
            f'  epsg: {epsg}\n'
            f'\n'
            f'{sampling}'
            f'\n'
            f'toposcale:\n'
            f'  LW_terrain_contribution: True       # longwave emitted by the surrounding terrain\n'
            f'\n'
            f'outputs:\n'
            f'  exports: [netcdf]                   # written by topopyscale run, e.g. [netcdf, fsm, cryogrid]\n')


def _init(args, ask=None):
    folder = Path(args.folder)
    config = folder / 'config.yml'
    if config.exists() and not args.force:
        print(f'{config} exists: use --force to overwrite it', file=sys.stderr)
        return 1
    if args.interactive or not (args.dem and args.start and args.end):
        if ask is None and not sys.stdin.isatty():
            print('--dem, --start and --end are needed (or run topopyscale init in a terminal: it asks for them)',
                  file=sys.stderr)
            return 1
        from TopoPyScale import config_wizard
        given = {'dem.file': args.dem, 'dem.epsg': args.epsg, 'project.start': args.start, 'project.end': args.end,
                 'sampling.toposub.n_clusters': args.clusters, 'sampling.points.csv_file': args.points,
                 'sampling.points.name_column': args.name_column, config_wizard.ui.CPU_CORES: args.cores}
        if args.points:
            given['sampling.method'] = 'points'
        try:
            config_wizard.Wizard(folder, ask=ask or input, given=given,
                                 advanced=True if args.interactive else None).run()
        except (KeyboardInterrupt, EOFError):
            print('\ninit stopped: no config.yml written', file=sys.stderr)
            return 1
        return 0
    dem_dir = folder / 'inputs' / 'dem'
    for d in [dem_dir, folder / 'inputs' / 'climate']:
        d.mkdir(parents=True, exist_ok=True)
    names = {}
    for kind, f in [('dem', args.dem), ('points', args.points)]:
        if f is None:
            continue
        f = Path(f)
        if f.is_file() and f.resolve().parent != dem_dir.resolve():
            shutil.copy2(f, dem_dir / f.name)
            print(f'{f} copied to {dem_dir}')
        elif not (dem_dir / f.name).is_file():
            print(f'note: put {f.name} in {dem_dir}', file=sys.stderr)
        names[kind] = f.name
    epsg = args.epsg or _epsg_of(dem_dir / names['dem'])
    if epsg is None:
        print('--epsg is needed: the projection of the DEM could not be read', file=sys.stderr)
        return 1
    config.write_text(config_text(names['dem'], epsg, args.start, args.end, clusters=args.clusters or 50,
                                  points=names.get('points'), name_column=args.name_column or 'name',
                                  cores=args.cores or 1))
    config_schema.load_config(config)       # the file written is valid
    print(f'{config} written. Next: topopyscale check {config}, then topopyscale run {config}')
    return 0


# ---------------------------------------------------------------------------------------------- check, status, run
def _summary(cfg):
    c = cfg
    src = c.climate[c.project.climate]
    from TopoPyScale import provenance as pv
    lines = [f'  software   TopoPyScale {pv.software_label(pv.software())}',
             f'  period     {c.project.start} to {c.project.end} ({c.project.climate}, {src.timestep})',
             f'  DEM        {c.dem.file} (EPSG:{c.dem.epsg})']
    method = str(c.sampling.method).lower()
    if method in ('toposub', 'cluster', 'clusters'):
        t = c.sampling.toposub
        extra = ', '.join(f'{k} {t[k]}' for k in ['clustering_mask', 'clustering_groups'] if t[k])
        lines.append(f'  sampling   {t.n_clusters} clusters ({t.clustering_method}{", " + extra if extra else ""})')
    elif method in ('points', 'point'):
        lines.append(f'  sampling   points of {c.sampling.points.csv_file}')
    else:
        lines.append(f'  sampling   {method}')
    from TopoPyScale import topo_export as te
    exports = ', '.join(n for n, _ in te.parse_exports(c.outputs.exports)) or 'none'
    lines.append(f'  exports    {exports}')
    lines.append(f'  cores      {c.project.parallelization.setting.multicore.CPU_cores}')
    from TopoPyScale import variables as tv
    lines.append('  what the target variables take:')
    lines += [f'    {line}' for line in tv.from_config(c).describe()]
    return '\n'.join(lines)


def _directory_override(config):
    """project.directory: the folder of the config file, unless the config gives one."""
    with open(config) as f:
        raw = yaml.safe_load(f) or {}
    if (raw.get('project') or {}).get('directory'):
        return {}
    return {'project.directory': str(Path(config).resolve().parent)}


def _project(args, inspect=False):
    """
    The Topoclass of a config. inspect (check, status): no log file, no messages, and nothing deleted, even with
    outputs.file.clean_outputs or clean_FSM set.
    """
    from TopoPyScale.topoclass import Topoclass
    if not Path(args.config).is_file():
        raise FileNotFoundError(f'{args.config} not found (topopyscale init creates one)')
    overrides = {**_directory_override(args.config), **overrides_from(args)}
    if inspect:
        overrides = {'project.log_file': False, 'project.verbose': False, **overrides,
                     'outputs.file.clean_outputs': False, 'outputs.file.clean_FSM': False}
    return Topoclass(args.config, overrides=overrides)


def _check(args):
    if not Path(args.config).is_file():
        raise FileNotFoundError(f'{args.config} not found (topopyscale init creates one)')
    cfg, messages = config_schema.load_config(args.config, {**_directory_override(args.config),
                                                            **overrides_from(args)})
    print(f'{args.config}: valid')
    print(_summary(cfg))
    from TopoPyScale import reproduce
    for m in messages + reproduce.check(cfg.get(reproduce.ENV_KEY)):
        print(f'  note: {m}')
    directory = Path(cfg.project.directory)
    dem_path = Path(directory, cfg.dem.path or 'inputs/dem', cfg.dem.file)
    if not dem_path.is_file():
        print(f'  DEM {dem_path} not found: it is downloaded when the project runs if project.extent is given'
              if cfg.project.extent else f'  DEM {dem_path} not found, and no project.extent to download one')
        return 0 if cfg.project.extent else 1
    print()
    print(_project(args, inspect=True).status().to_string())
    return 0


def _status(args):
    print(_project(args, inspect=True).status().to_string())
    return 0


def _run(args):
    mp = _project(args)
    status = mp.run(until=args.until, rerun_from=args.rerun_from)
    print(status.to_string())
    return 0


def _report(args):
    path = _project(args, inspect=True).report(path=args.output, points=args.points)
    print(f'{path} ({path.stat().st_size / 1e6:.1f} MB): open it in a browser')
    return 0


if __name__ == '__main__':
    sys.exit(main())
