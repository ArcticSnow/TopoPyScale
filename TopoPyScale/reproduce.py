"""
outputs/reproduce.yml: what made the outputs of a project, to make them again.

The file is a config.yml holding the complete configuration of the project (every key with the value used, the
defaults and the values TopoPyScale works out, such as the pressure levels, included), and under the key
topopyscale_environment the software that made the outputs: TopoPyScale version and git commit (with its local
changes, if any), Python, the versions of the main packages, the command installing that TopoPyScale, and when each
step last wrote its output. It is updated each time a step writes an output.

To make the outputs again, install the TopoPyScale it gives, then run it as a config:

    topopyscale run outputs/reproduce.yml

Topoclass (and topopyscale check) say when the TopoPyScale running differs from the one recorded. Each output also
holds its own software record (provenance.software()), so it can be traced when copied without the file.

S. Filhol, J. Fiddes and contributors
"""
import datetime
import logging
from pathlib import Path

import yaml

from TopoPyScale import provenance as pv

logger = logging.getLogger(__name__)

ENV_KEY = 'topopyscale_environment'
FILE = 'reproduce.yml'
HEADER = """\
# How the outputs of this project were made, to make them again (written by TopoPyScale, updated at each step).
# 1. Install the TopoPyScale given in topopyscale_environment.install
# 2. topopyscale run {path}
# The rest of the file is the complete configuration: every key with the value used, defaults included.
"""


def complete_config(config):
    """
    The configuration of a project as plain data: every key of the schema with the value used (defaults included).

    Args:
        config: configuration of Topoclass (config_schema.load_config, completed by Topoclass)

    Returns:
        dict: nested sections; values given in Python that YAML cannot hold (an xarray hook) are listed in hooks
        list: keys of these values
    """
    from TopoPyScale import config_schema as cs
    out, hooks = {}, []
    for key in cs._keys_for(config):
        value = cs._get(config, key)
        if not isinstance(value, dict) and hasattr(value, 'dims') and hasattr(value, 'values'):
            hooks.append(key)
        cs._set(out, key, pv.jsonable(value))
    return out, hooks


def read(path):
    """The topopyscale_environment of a reproduce.yml (or of a config holding one), {} if none."""
    try:
        with open(path) as f:
            return (yaml.safe_load(f) or {}).get(ENV_KEY) or {}
    except (OSError, yaml.YAMLError, AttributeError):
        return {}


def write(config, step, path=None):
    """
    Update outputs/reproduce.yml after a step wrote its output: the complete configuration, the software running
    and the time and software of each step.

    Args:
        config: configuration of the project (Topoclass.config)
        step (str): step that wrote its output (dem_param, sampling, horizons, downscaling, export:<name>)
        path (Path): file. Default outputs/reproduce.yml

    Returns:
        Path of the file
    """
    path = Path(path or Path(config.outputs.path) / FILE)
    steps = read(path).get('steps') or {}
    sw = pv.software()
    steps[step] = {'made': datetime.datetime.now().isoformat(timespec='seconds'),
                   'topopyscale': pv.software_label(sw)}
    cfg, hooks = complete_config(config)
    cfg['project']['directory'] = str(Path(config.project.directory).resolve())
    env = {'topopyscale': sw['topopyscale']}
    env.update({k: sw[k] for k in ('commit', 'branch', 'dirty', 'url', 'changed_files', 'changes_sha') if k in sw})
    env['install'] = pv.install_command(sw)
    env.update({'python': sw['python'], 'platform': sw['platform'], 'packages': sw['packages'], 'steps': steps})
    notes = []
    if sw.get('dirty'):
        notes.append('TopoPyScale had local changes not in any commit (changed_files): the commit alone does not '
                     'make the same outputs')
    labels = {s['topopyscale'] for s in steps.values() if isinstance(s, dict)}
    if len(labels) > 1:
        notes.append(f'the steps were run by different TopoPyScale versions ({", ".join(sorted(labels))})')
    if hooks:
        notes.append(f'{", ".join(hooks)}: values given in Python (arrays), not held by this file')
    if notes:
        env['notes'] = notes
    text = HEADER.format(path=path) + yaml.safe_dump({ENV_KEY: env, **cfg}, sort_keys=False, allow_unicode=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.yml.tmp')
    tmp.write_text(text)
    tmp.replace(path)
    return path


def check(env):
    """
    Messages when the software recorded in a reproduce.yml differs from the one running: [] if the same.

    Args:
        env (dict): topopyscale_environment of the config
    """
    if not env:
        return []
    diff = pv.software_changes(env)
    if not diff:
        return []
    return [f'this configuration was run with TopoPyScale {pv.software_label(env)}, this is '
            f'{pv.software_label(pv.software())} ({"; ".join(diff)}): the outputs may differ. To make the same '
            f'outputs, install it with: {env.get("install") or pv.install_command(env)}']
