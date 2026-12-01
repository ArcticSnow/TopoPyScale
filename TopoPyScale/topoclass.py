"""
Toposcale class definition

S. Filhol, September 2021

project/
    config.ini
    -> input/
        -> dem/
        -> climate/
    -> output/

"""
import copy
from types import SimpleNamespace
import json
import os
import shutil
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr
from sklearn.preprocessing import StandardScaler
from pathlib import Path

from TopoPyScale import fetch_dem as fd
from TopoPyScale import fetch_era5 as fe
from TopoPyScale import era5_store as es
from TopoPyScale import log as tps_log
from TopoPyScale import config_schema
from TopoPyScale import provenance as pv
from TopoPyScale import reproduce as rp
from TopoPyScale import variables as tv
from datetime import datetime
from TopoPyScale import solar_geom as sg
from TopoPyScale import topo_export as te
from TopoPyScale import topo_obs as tpo
from TopoPyScale import topo_param as tp
from TopoPyScale import topo_plot as tpl
from TopoPyScale import topo_sub as ts
from TopoPyScale import topo_scale_zarr as tz
from TopoPyScale import wind as wnd
from TopoPyScale import surface_effect as se
from TopoPyScale import topo_utils as tu
from TopoPyScale import topo_checks as tc
from TopoPyScale import topo_report as trp
from TopoPyScale import dem_layers as dl
import logging

logger = logging.getLogger(__name__)

# toposcale options that change how the downscaling runs, not its results
_NOT_RESULTS = ('physics_checks', 'save_solar_geometry', 'point_block', 'time_block')


def _toposcale_settings(toposcale):
    """
    The settings of the toposcale section that change the downscaled values. An option added after 1.2 is left out
    while it is off, so that the stores of earlier versions stay up to date.
    """
    settings = {k: v for k, v in dict(toposcale).items() if k not in _NOT_RESULTS}
    if str((settings.get('precip_phase') or {}).get('method', 'none') or 'none').lower() == 'none':
        settings.pop('precip_phase', None)
    return settings
# steps of Topoclass.run(), in order
STEPS = ('climate', 'dem_param', 'sampling', 'horizons', 'downscaling', 'exports')
_EXPORT_RECORDS = 'exports.json'

class Topoclass(object):
    """
    A downscaling project: its configuration, and the steps from the DEM and ERA5 to the downscaled points.

    run() runs the steps (get_era5, compute_dem_param, extract_topo_param, compute_horizon, downscale_climate,
    export), each reusing its output when up to date (status()). Their outputs are mp.terrain (DEM parameters),
    mp.points (points or cluster centroids), mp.horizons and mp.downscaled, read from the outputs folder when first
    used.

    Args:
        config_file (str, Path or dict): config.yml, or the configuration as a dictionary
        overrides (dict): values replacing those of the config, as dotted keys ({'sampling.toposub.n_clusters': 30})
            or nested sections. Missing keys take the defaults of config_schema.SCHEMA, and the values are checked
            (ConfigError lists every problem).
    """

    def __init__(self, config_file, overrides=None):

        if not isinstance(config_file, dict) and not Path(config_file).is_file():
            raise FileNotFoundError(f'Config file {config_file} not found (current directory: {os.getcwd()})')
        self._config_source = copy.deepcopy(config_file) if isinstance(config_file, dict) else Path(config_file)
        self._overrides = config_schema.flat_overrides(overrides)
        self.config, self._config_messages = config_schema.load_config(self._config_source, self._overrides)
        self._configure(clean=True)

    def update(self, overrides=None, **sections):
        """
        Change the configuration of the project. The steps run after it reuse the outputs that the change does not
        affect, and recompute the others (see status()).

        Args:
            overrides (dict): values to change, as dotted keys ({'sampling.toposub.n_clusters': 30}) or nested
                sections
            **sections: sections to change, e.g. sampling={'toposub': {'n_clusters': 30}}

        Example:
            mp.update({'project.end': '2021-12-31'})
            mp.status()          # which outputs the change makes out of date
            mp.downscale_climate()
        """
        self._overrides.update(config_schema.flat_overrides({**(overrides or {}), **sections}))
        self.config, self._config_messages = config_schema.load_config(self._config_source, self._overrides)
        self._configure(clean=False)
        for m in self._config_messages:
            logger.warning(f'config: {m}')

    def _configure(self, clean):
        """Paths, folders, logging, DEM, pressure levels and extent of the project, from self.config."""
        first = not hasattr(self, 'log_file')
        self.config.project.directory = Path(self.config.project.directory or os.getcwd())

        self.config.outputs.path = Path(self.config.project.directory, self.config.outputs.directory)
        self.config.outputs.tmp_path = self.config.outputs.path / 'tmp'
        self.config.outputs.downscaled = self.config.outputs.path / 'downscaled'

        if clean and self.config.outputs.file.clean_outputs:
            # remove outputs directory because if results already exist this causes concat of netcdf files
            shutil.rmtree(self.config.outputs.path, ignore_errors=True)
            logger.info('---> Output directory cleaned')

        # remove output fsm directory
        if clean and self.config.outputs.file.clean_FSM:
            for folder in ['fsm_sims', 'ensemble']:
                path = self.config.project.directory / folder
                if path.exists():
                    shutil.rmtree(path)
                    logger.info(f'---> {folder} directory cleaned')


        # climate path
        if os.path.isabs(self.config.climate[self.config.project.climate].path):
            # modify pth handling with Path
            self.config.climate.path = Path(self.config.climate[self.config.project.climate].path)

        else:
            #self.config.climate.path = self.config.project.directory / 'inputs' / 'climate'
            self.config.climate.path = self.config.project.directory / Path(self.config.climate[self.config.project.climate].path)
            self.config.climate.tmp_path = self.config.climate.path / 'tmp'
            # check if tree directory exists. If not create it
            self.config.climate.path.mkdir(parents=True, exist_ok=True)
            self.config.climate.tmp_path.mkdir(parents=True, exist_ok=True)

        # pandas and the ERA5 request use lower-case frequencies ('1h', not '1H')
        climate_source = self.config.climate[self.config.project.climate]
        if isinstance(climate_source.timestep, str):
            climate_source.timestep = climate_source.timestep.lower()

        self.config.outputs.path.mkdir(parents=True, exist_ok=True)
        self.config.outputs.tmp_path.mkdir(parents=True, exist_ok=True)
        self.config.outputs.downscaled.mkdir(parents=True, exist_ok=True)
        if first:
            self.log_file = self._setup_logging()
            for m in self._config_messages:   # once the log is set up
                logger.warning(f'config: {m}')
            for m in rp.check(self.config.get(rp.ENV_KEY)):
                logger.warning(m)

        if not self.config.dem.path:
            self.config.dem.path = self.config.project.directory / 'inputs' / 'dem'
        else:
            # relative to the project directory, absolute paths are kept as they are
            self.config.dem.path = Path(self.config.project.directory, self.config.dem.path)
        self.config.dem.path.mkdir(parents=True, exist_ok=True)

        self.config.dem.filepath = self.config.dem.path / self.config.dem.file
        if not self.config.dem.filepath.exists() and not self.config.project.extent:
            raise ValueError(f'DEM {self.config.dem.filepath} not found, and no project.extent to download one: '
                             f'give extent as [latN, latS, lonW, lonE]')
        # extent and pressure levels from the DEM now if it is there; a missing DEM is downloaded by the first step
        # that needs it, so that creating a project (topopyscale check, status) downloads nothing
        self._dem_ready = False
        if self.config.dem.filepath.exists():
            self._prepare_dem()

        # outputs of the steps, loaded from the outputs folder when first read (see _get)
        self._state = {}
        self.toposub = self.Toposub(self)
        self.plot = Plotting(self)
        self.ds_solar = None

        if self.config.project.climate.lower() == 'era5':
            self.era5_obj = fe.FetchERA5(config=self.config)

        if self.config.project.climate.lower() == 'ifs_forecast' and first:
            self._prepare_dem()
            self.get_ifs_forecast()

    def _prepare_dem(self):
        """
        Download the DEM if missing (from project.extent), then set the pressure levels from it when
        climate.<source>.plevels is not given, and project.extent from it when not given. Done once, by the steps
        that need them, so that creating a project does not download anything.
        """
        if self._dem_ready:
            return
        c = self.config
        names = ['latN', 'latS', 'lonW', 'lonE']
        if c.project.extent and not isinstance(c.project.extent, dict):
            c.project.extent = dict(zip(names, c.project.extent))
        if not c.dem.filepath.exists():
            logger.info(f'---> DEM {c.dem.file} not found: downloading it for the extent {c.project.extent}')
            fd.fetch_dem(str(c.dem.path), c.project.extent, c.dem.epsg, c.dem.file)
        clim = c.climate[c.project.climate]
        if not clim.plevels:
            clim.plevels, zmax = config_schema.plevels_for_dem(c.dem.filepath)
            logger.info(f'---> {c.project.climate}.plevels not set: {min(clim.plevels)} to {max(clim.plevels)} hPa '
                        f'({len(clim.plevels)} levels), above the highest DEM cell ({zmax:.0f} m)')
        if not c.project.extent:
            c.project.extent = tp.get_extent_latlon(c.dem.filepath, c.dem.epsg)
        e = c.project.extent
        logger.info(f'---> Project extent: N {np.round(e.get("latN"), 2)}, S {np.round(e.get("latS"), 2)}, '
                    f'W {np.round(e.get("lonW"), 2)}, E {np.round(e.get("lonE"), 2)}')
        self._dem_ready = True

    # ------------------------------------------------------------------ outputs of the steps
    def _get(self, step):
        """
        Output of a step: in memory, or read from the outputs folder the first time (with a warning if it is out of
        date). None if the step has not run.
        """
        state = self.__dict__.setdefault('_state', {})
        if state.get(step) is None and getattr(self, 'config', None) is not None and self.config.outputs.path:
            path = self._output_path(step)
            if path.exists():
                state[step] = self._read_output(step, path)
                self._warn_if_out_of_date(step, path)
        return state.get(step)

    def _set(self, step, value):
        self.__dict__.setdefault('_state', {})[step] = value

    def _read_output(self, step, path):
        if step == 'dem_param':
            return xr.open_dataset(path)
        if step == 'sampling':
            return pd.read_pickle(path)
        if step == 'horizons':
            with xr.open_dataarray(path, engine='h5netcdf') as da:
                return da.load()
        times = self._project_times()           # the store may hold more time steps than the project period
        return tu.open_downscaled_store(path).sel(time=slice(times[0], times[-1]))

    def _changes(self, step):
        """What changed since the output of a step was made: [] if up to date, None if it has no record."""
        if step == 'downscaling':
            if self._saved(step) is None:
                return None
            plan = self._downscaling_plan()
            return [] if plan.mode == 'none' else plan.reasons
        return pv.changes(self._saved(step), self._expected(step))

    def _warn_if_out_of_date(self, step, path):
        try:
            diff = self._changes(step)
        except Exception:           # the warning is a convenience: never fail a read on it
            return
        if diff:
            logger.warning(f'{path.name} is out of date ({"; ".join(diff)}): mp.run() recomputes it')

    @property
    def terrain(self):
        """DEM parameters (outputs/ds_param.nc): elevation, slope, aspect, svf, and the cluster maps."""
        return self._get('dem_param')

    @terrain.setter
    def terrain(self, value):
        self._set('dem_param', value)

    @property
    def points(self):
        """Points of the project (outputs/df_centroids.pck): cluster centroids, points of a csv, or DEM cells."""
        return self._get('sampling')

    @points.setter
    def points(self, value):
        self._set('sampling', value)

    @property
    def horizons(self):
        """Horizon angles of the points (outputs/da_horizon.nc), (azimuth, point_name), in radians."""
        return self._get('horizons')

    @horizons.setter
    def horizons(self, value):
        self._set('horizons', value)

    @property
    def downscaled(self):
        """Downscaled points (outputs/downscaled/down.zarr), (point_name, time), opened lazily."""
        return self._get('downscaling')

    @downscaled.setter
    def downscaled(self, value):
        self._set('downscaling', value)

    # names of earlier versions
    da_horizon = horizons
    downscaled_pts = downscaled

    def load_project(self):
        """
        Read the outputs of a project already run: DEM parameters, points, horizons, downscaled points (and the
        solar geometry if saved). They are also read when first used (mp.terrain, mp.points, mp.horizons,
        mp.downscaled), so this is only needed to read them all at once.
        """
        for step, name in [('dem_param', 'DEM parameters'), ('sampling', 'points'), ('horizons', 'horizons'),
                           ('downscaling', 'downscaled points')]:
            if self._get(step) is None:
                logger.warning(f'{self._output_path(step).name} not found: no {name}')
            else:
                logger.info(f'---> {self._output_path(step).name} loaded')
        solar = self.config.outputs.path / self.config.outputs.file.ds_solar
        if solar.is_file():
            self.ds_solar = xr.open_dataset(solar)
            logger.info(f'---> Solar file {solar.name} loaded')

    class Toposub:
        """
        DEM parameters and points of a project (mp.toposub.ds_param, mp.toposub.df_centroids), with plots of the
        clusters. The data are those of the project: mp.toposub.ds_param is mp.terrain, mp.toposub.df_centroids is
        mp.points.
        """

        def __init__(self, project=None):
            self._project = project
            self._own = {}
            self.kmeans_obj = None
            self.scaler = None

        def _value(self, name, step):
            return self._own.get(name) if self._project is None else self._project._get(step)

        def _store(self, name, step, value):
            if self._project is None:
                self._own[name] = value
            else:
                self._project._set(step, value)

        ds_param = property(lambda self: self._value('ds_param', 'dem_param'),
                            lambda self, v: self._store('ds_param', 'dem_param', v))
        df_centroids = property(lambda self: self._value('df_centroids', 'sampling'),
                                lambda self, v: self._store('df_centroids', 'sampling', v))

        @property
        def dem_path(self):
            return None if self._project is None else self._project.config.dem.filepath

        @property
        def project_directory(self):
            return None if self._project is None else self._project.config.project.directory

        def plot_clusters_map(self, var='cluster_labels', cmap=plt.cm.hsv, figsize=(14, 10)):
            ts.plot_center_clusters(self.dem_path, self.ds_param, self.df_centroids, var=var, cmap=cmap,
                                    figsize=figsize)

        def write_landform(self):
            ts.write_landform(self.dem_path, self.ds_param, self.project_directory)

    def compute_dem_param(self):
        """
        Slope, aspect and sky view factor of the DEM, in outputs/ds_param.nc. The sky view factor, the slow one, is
        computed only if the project needs it (the target variables, see needs, or the clustering features). An
        existing file is reused if it was made from the same DEM, and recomputed otherwise (see status()).
        """
        self._prepare_dem()
        fname = self.config.outputs.path / self.config.outputs.file.ds_param
        expected = self._expected('dem_param')
        reused = self._reuse(fname, self._saved('dem_param'), expected)
        self._set('dem_param', None)
        if not self.needs.svf:
            logger.info('---> Sky view factor not needed by the target variables and clustering features: skipped')
        self.toposub.ds_param = tp.compute_dem_param(self.config.dem.filepath,
                                                     fname=self.config.outputs.file.ds_param,
                                                     project_directory=self.config.project.directory,
                                                     output_folder=self.config.outputs.path,
                                                     n_processes=self.config.project.parallelization.setting.multicore.CPU_cores,
                                                     attrs={pv.ATTR: pv.dumps(expected)}, svf=self.needs.svf)
        changed = self._update_layers(fname)
        if not reused or changed:
            self._note_output('dem_param')

    def _update_layers(self, fname):
        """
        Put the extra layers of dem.layers in ds_param (see dem_layers.py): those added or changed are put on the DEM
        grid, those removed dropped, and the file written again. Returns whether anything changed.
        """
        ds = self.toposub.ds_param
        layers = dl.specs(self.config)
        if not layers and dl.ATTR not in ds.attrs:
            return False
        ds, changes = dl.update(ds, layers, self.config.dem.epsg)
        if not changes:
            return False
        for change in changes:
            logger.info(f'---> {change}')
        tmp = fname.with_name(fname.name + '.part')
        te.to_netcdf(ds, fname=tmp)
        os.replace(tmp, fname)
        self.toposub.ds_param = xr.load_dataset(fname)      # the values as stored, as when read by a later run
        return True

    @property
    def needs(self):
        """
        What the target variables of the project take (variables.from_config): the variables downscaled (those of
        outputs.variables, and those its exports need), the ERA5 fields, the DEM parameters, the horizons and the
        solar geometry.
        """
        return tv.from_config(self.config)

    def _dem_parameters(self):
        """DEM parameters of ds_param for the points: those in the file and those the project needs."""
        ds = self.__dict__.get('_state', {}).get('dem_param')
        have = set()
        if ds is not None:
            have = {v for v in ('slope', 'aspect', 'svf') if v in ds}
        elif self._output_path('dem_param').is_file():
            with xr.open_dataset(self._output_path('dem_param'), engine='h5netcdf') as d:
                have = {v for v in ('slope', 'aspect', 'svf') if v in d}
        return sorted(have | {'slope', 'aspect'} | ({'svf'} if self.needs.svf else set()))

    # ------------------------------------------------------------------ provenance of the outputs
    def _note_output(self, step):
        """Record in outputs/reproduce.yml that a step wrote its output (never fails the step)."""
        try:
            rp.write(self.config, step)
        except Exception as e:
            logger.warning(f'{rp.FILE} not updated ({type(e).__name__}: {e})')

    def _output_path(self, step):
        c = self.config
        return {'dem_param': c.outputs.path / c.outputs.file.ds_param,
                'sampling': c.outputs.path / c.outputs.file.df_centroids,
                'horizons': c.outputs.path / c.outputs.file.da_horizon,
                'downscaling': c.outputs.downscaled / self._downscaled_store_name()}[step]

    def _saved(self, step):
        """Provenance record stored in the output of a step, None if the output or its record is missing."""
        ds = self.__dict__.get('_state', {}).get('dem_param')     # in memory, without reading it
        if step == 'dem_param' and ds is not None and pv.ATTR in ds.attrs:
            return pv.loads(ds.attrs[pv.ATTR])
        path = self._output_path(step)
        if not path.exists():
            return None
        try:
            if step == 'sampling':
                return pv.loads(pd.read_pickle(path).attrs.get(pv.ATTR))
            if step == 'downscaling':
                return pv.read_zarr_attr(path)
            if step == 'horizons':
                with xr.open_dataarray(path, engine='h5netcdf') as da:
                    return pv.loads(da.attrs.get(pv.ATTR))
            with xr.open_dataset(path, engine='h5netcdf') as ds:
                return pv.loads(ds.attrs.get(pv.ATTR))
        except Exception as e:      # unreadable output: recomputed
            logger.info(f'     {path.name} unreadable ({type(e).__name__}): its provenance is unknown')
            return None

    def _expected(self, step):
        """Provenance record a step would write now, from the config and the current inputs."""
        c = self.config
        cores = c.project.parallelization.setting.multicore.CPU_cores
        if step == 'dem_param':
            return pv.record(step, {}, {'dem': pv.file_signature(c.dem.filepath)})
        if step == 'sampling':
            method = c.sampling.method.lower()
            # the DEM parameters the points get: with the sky view factor added, the points are computed again
            settings = {'method': method, 'epsg': c.dem.epsg, 'dem_parameters': self._dem_parameters()}
            inputs = {'dem_param': pv.signature(self._saved('dem_param'))}
            if method in ('toposub', 'cluster', 'clusters'):
                t = c.sampling.toposub
                settings['toposub'] = {k: t[k] for k in ['clustering_method', 'n_clusters', 'random_seed',
                                                         'clustering_features']}
                if str(t.clustering_method).lower() == 'minibatchkmean':
                    settings['toposub']['batch_cores'] = cores     # the mini-batch size is 256 x cores
                layers = dl.specs(c)
                for k in ['clustering_mask', 'clustering_groups', 'clustering_group_weights']:
                    if t[k] and t[k] not in layers:
                        inputs[k] = pv.file_signature(Path(c.project.directory, t[k]))
                used = dl.used_in_clustering(c)
                if used:
                    # a layer the clustering uses: the points are computed again when it changes
                    settings['layers'] = {n: dl.settings(layers[n]) for n in used}
                    inputs.update({f'layer_{n}': pv.file_signature(layers[n]['file']) for n in used})
            elif method in ('points', 'point'):
                settings['points'] = {'name_column': c.sampling.points.name_column}
                inputs['csv'] = pv.file_signature(self._points_csv())
            return pv.record(step, settings, inputs)
        df = self.__dict__.get('_state', {}).get('sampling')
        if df is None and self._output_path('sampling').is_file():
            df = pd.read_pickle(self._output_path('sampling'))
        if step == 'horizons':
            return pv.record(step, {'horizon_increments': c.dem.horizon_increments},
                             {'dem': pv.file_signature(c.dem.filepath),
                              'points': pv.frame_signature(df, ['point_name', 'x', 'y'])})
        if step == 'downscaling':
            src = c.climate[c.project.climate]
            needs = self.needs
            # the period is not a setting: the time steps of the store are followed one by one (_downscaling_plan)
            settings = {'epsg': c.dem.epsg,
                        'climate': {'source': c.project.climate, 'store': src.zarr_store, 'timestep': src.timestep,
                                    'accumulation_window': src.accumulation_window,
                                    'precip_lapse_rate': c.climate.precip_lapse_rate,
                                    'precip_lapse_rate_max_factor': c.climate.precip_lapse_rate_max_factor},
                        'toposcale': _toposcale_settings(c.toposcale),
                        'variables': needs.targets}
            store = c.climate.path / src.zarr_store
            points = pv.signature(self._saved('sampling')) or pv.frame_signature(df, ['point_name', 'x', 'y'])
            inputs = {'points': points,
                      'horizons': pv.signature(self._saved('horizons')) if needs.horizons else None,
                      'dem_param': pv.signature(self._saved('dem_param')),
                      'climate_store': pv.climate_layout(store, needs.plev + needs.surf)}
            se_cfg = c.toposcale.surface_effect or {}
            for k in ['coefficients', 'context_dem']:
                if se_cfg.get(k):
                    inputs[f'surface_effect_{k}'] = pv.file_signature(Path(c.project.directory, se_cfg[k]))
            return pv.record(step, settings, inputs)
        raise ValueError(f'unknown step {step}')

    def _reuse(self, path, saved, expected, reuse_unknown=True):
        """
        Whether the output of a step can be reused: True if it holds the same provenance (or none, for outputs of
        TopoPyScale 1.1 and earlier, if reuse_unknown is true or a function returning true). An output that
        differs is removed, and False returned.
        """
        if not path.exists():
            return False
        diff = pv.changes(saved, expected)
        if diff is None and (reuse_unknown() if callable(reuse_unknown) else reuse_unknown):
            logger.info(f'---> {path.name}: made by an earlier version (no provenance), reused. Delete it to '
                        f'recompute')
            return True
        if diff == []:
            logger.info(f'---> {path.name} up to date: reused')
            return True
        why = 'no provenance' if diff is None else '; '.join(diff)
        logger.info(f'---> {path.name} out of date ({why}): recomputing')
        if path.is_dir():
            shutil.rmtree(path)
        else:
            path.unlink()
        return False

    def status(self):
        """
        State of the outputs of each step: up to date, out of date (with what changed), missing, or made by an
        earlier version.

        A step after one that is missing or out of date is out of date too: it is recomputed after it, unless the
        new output of the step before gives it the same inputs.

        Horizons are 'not needed' when no target variable needs the shortwave.

        Returns:
            dataframe: one row per step (dem_param, sampling, horizons, downscaling): file, state, changes, and the
                TopoPyScale that made the output (made with: version, and git commit if it came from git)
        """
        rows, stale = [], None
        for step in ['dem_param', 'sampling', 'horizons', 'downscaling']:
            path = self._output_path(step)
            if step == 'horizons' and not self.needs.horizons:
                rows.append((step, path.name, 'not needed', 'no shortwave among the target variables', ''))
            elif not path.exists():
                rows.append((step, path.name, 'missing', '', ''))
            else:
                diff = self._changes(step)
                state = 'earlier version' if diff is None else 'up to date' if not diff else 'out of date'
                if state == 'up to date' and stale:
                    state, diff = 'out of date', [f'follows {stale}']
                made = pv.software_label((self._saved(step) or {}).get('software'))
                rows.append((step, path.name, state, '; '.join(diff or []), made))
            if rows[-1][2] in ('missing', 'out of date') and stale is None:
                stale = step
        return pd.DataFrame(rows, columns=['step', 'file', 'state', 'changes', 'made with']).set_index('step')

    # ------------------------------------------------------------------ whole workflow
    def run(self, until='exports', rerun_from=None):
        """
        Run the steps of the project in order: climate (get_era5), dem_param, sampling, horizons, downscaling and
        exports (outputs.exports). Each step reuses its output when it is up to date (see status()), so running
        again after a change recomputes only what the change affects.

        Args:
            until (str): last step to run. Default: exports
            rerun_from (str): recompute this step and the steps after it even if they are up to date

        Returns:
            dataframe: status() after the run

        Example:
            mp = Topoclass('config.yml')
            mp.run()                         # or, from a terminal: topopyscale run
            mp.run(until='sampling')         # look at the clusters before downscaling (outputs/report.html)
        """
        for name, value in [('until', until), ('rerun_from', rerun_from)]:
            if value is not None and value not in STEPS:
                raise ValueError(f'{name}: {value!r} is not a step ({", ".join(STEPS)})')
        if rerun_from == 'climate':
            raise ValueError('rerun_from: the climate store is not recomputed; get_era5() fetches what is missing. '
                             'Delete the store to fetch it again')
        steps = STEPS[:STEPS.index(until) + 1]
        if rerun_from:
            self._remove_outputs(STEPS[STEPS.index(rerun_from):])
        actions = {'climate': self._fetch_climate, 'dem_param': self.compute_dem_param,
                   'sampling': self.extract_topo_param, 'horizons': self.compute_horizon,
                   'downscaling': self.downscale_climate, 'exports': self.export}
        for step in steps:
            logger.info(f'===== {step}')
            actions[step]()
            if step == 'sampling' and self._fuzzy():
                self.memberships()
        if self.config.outputs.report:
            try:
                self.report()
            except Exception as e:      # the report is a view of the outputs: it never fails a run
                logger.warning(f'{trp.FILE} not written ({type(e).__name__}: {e})')
        return self.status()

    def report(self, path=None, points=None, max_values=trp.MAX_VALUES):
        """
        Write the report of the project in one HTML file, outputs/report.html: a map of the points coloured by a
        terrain parameter, an extra layer or a downscaled variable (over the period, by date, or by hour of the day),
        the series and diurnal cycle of each point against the domain mean, the table of the points, the state of the
        outputs, the physics checks, the exports and the configuration. It opens in a browser without a server or a
        network. It shows the outputs that exist, from any step on. mp.run() writes it at the end (outputs.report).
        See topo_report.py.

        Args:
            path (str): file. Default outputs/report.html
            points (list): names of points whose daily series are embedded when the maps over time are coarser
                (long periods, many points). Others are chosen over the range of elevations
            max_values (int): values of the maps over time (points x steps x variables): the size of the file

        Returns:
            Path: the report
        """
        return trp.write(self, path=path, points=points, max_values=max_values)

    def _fetch_climate(self):
        """
        Climate step of run(): get_era5(), except for a store converted from netcdf files (by TopoPyScale 1.1 and
        earlier, or by fetch_era5.netcdf_to_zarr), which get_era5() cannot extend: it is used if it covers the
        project period, rebuilt from the netcdf files of the climate folder if they cover it.
        """
        c = self.config
        if c.project.climate.lower() != 'era5':
            logger.info(f'---> climate {c.project.climate}: fetched when the project was created')
            return
        store = c.climate.path / c.climate[c.project.climate].zarr_store
        if store.exists() and es.store_gaps(store, c.project.start, c.project.end) is None:
            self._climate_store()
            times = pd.DatetimeIndex(xr.open_zarr(str(store)).time.values)
            end = pd.Timestamp(c.project.end) + pd.Timedelta('1D') - pd.Timedelta('1h')
            if times.min() > pd.Timestamp(c.project.start) or times.max() < end:
                raise ValueError(f'{store.name} was converted from netcdf files and covers {times.min()} to '
                                 f'{times.max()}, not the project period. Delete it: get_era5() then fetches the '
                                 f'period (importing the netcdf files of {c.climate.path.name}/ it finds)')
            logger.info(f'---> {store.name} (converted from netcdf files) covers the project period: not fetched')
            return
        self.get_era5()

    def _remove_outputs(self, steps):
        """Remove the outputs of steps, so that they are recomputed."""
        for step in steps:
            if step == 'climate':
                continue
            if step == 'exports':
                (self.config.outputs.path / _EXPORT_RECORDS).unlink(missing_ok=True)
                continue
            path = self._output_path(step)
            if path.is_dir():
                shutil.rmtree(path)
            elif path.exists():
                path.unlink()
            logger.info(f'---> {path.name} removed: {step} is recomputed')
        if 'dem_param' in steps:
            self.toposub.ds_param = None
        if 'sampling' in steps:
            self.toposub.df_centroids = None

    # ------------------------------------------------------------------ exports
    def export(self, name=None, force=False, **options):
        """
        Write exports of the downscaled points: one export (name, with the options of its to_*() method), or those of
        outputs.exports. An export is skipped when the files it wrote are there and were made from the same
        downscaled store with the same options (records in outputs/exports.json).

        Args:
            name (str): export to write (see topo_export.EXPORTS). Default: those of outputs.exports
            force (bool): write even if up to date
            **options: options of the export given by name

        Example:
            mp.export('cryogrid', precip_partition='continuous')
        """
        exports = [(name.lower(), options)] if name else te.parse_exports(self.config.outputs.exports)
        if name and name.lower() not in te.EXPORTS:
            raise ValueError(f'export {name!r} is not one of {", ".join(te.EXPORTS)}')
        if not exports:
            logger.info('---> No exports (outputs.exports)')
            return
        self._load_for_exports()
        records_file = self.config.outputs.path / _EXPORT_RECORDS
        try:
            records = json.loads(records_file.read_text()) if records_file.is_file() else {}
        except ValueError:
            records = {}
        down = self._downscaled_signature()
        for ename, opts in exports:
            # an export given twice, with other options, is recorded once per options
            key = ename if [e for e, _ in exports].count(ename) == 1 else f'{ename}:{pv.dumps(opts)}'
            spec = {'name': ename, 'options': opts}
            if ename in te.EXPORT_VERSIONS:         # files of an earlier version are written again
                spec['version'] = te.EXPORT_VERSIONS[ename]
            expected = pv.record('export', spec, {'downscaling': down})
            saved = records.get(key, {})
            files = [self.config.outputs.path / f for f in saved.get('files', [])]
            if not force and down and pv.same(saved.get('record'), expected) and files and \
                    all(f.exists() for f in files):
                logger.info(f'---> export {ename} up to date: {len(files)} files kept')
                continue
            before = self._output_files()
            logger.info(f'---> export {ename}')
            te.EXPORTS[ename][0](self, **opts)
            after = self._output_files()
            written = sorted(str(f.relative_to(self.config.outputs.path)) for f, t in after.items()
                             if before.get(f) != t)
            records[key] = {'record': expected, 'files': written}
            records_file.write_text(json.dumps(records, indent=1))
            self._note_output(f'export {ename}')

    def _downscaled_signature(self):
        """Signature of the downscaled points of the project period: record, time steps computed, period."""
        saved = self._saved('downscaling')
        if saved is None:
            return None
        times = self._project_times()
        steps = pv.read_zarr_attr(self._output_path('downscaling'), pv.TIME_STEPS)
        return pv.signature({'record': saved, 'steps': steps, 'period': [str(times[0]), str(times[-1])]})

    def _output_files(self):
        """Files of the outputs folder (except the downscaled store, logs and tmp) and their modification times."""
        root = self.config.outputs.path
        skip = {root / 'downscaled', root / 'logs', root / 'tmp'}
        out = {}
        for dirpath, dirnames, filenames in os.walk(root):
            dirnames[:] = [d for d in dirnames if Path(dirpath, d) not in skip]
            for f in filenames:
                f = Path(dirpath, f)
                out[f] = f.stat().st_mtime_ns
        return out

    def _load_for_exports(self):
        """The exports read the downscaled points (and the points and DEM parameters), loaded when first used."""
        if self.downscaled is None:
            raise ValueError(f'No downscaled points in {self._output_path("downscaling")}: run downscale_climate() '
                             f'first')

    def _points_csv(self):
        f = Path(self.config.sampling.points.csv_file)
        return f if f.is_absolute() else Path(self.config.project.directory, 'inputs', 'dem', f)

    def search_optimum_number_of_clusters(self,
                                          cluster_range=np.arange(100, 1000, 200),
                                          scaler_type=StandardScaler(),
                                          plot=True):
        '''
        Function to test what would be an appropriate number of clusters
        Args:
            cluster_range (int array): numpy array or list of number of clusters to compute scores.

        Returns:

        '''
        logger.info('---> Testing number of clusters')
        logger.info(f'Computing scores for {cluster_range} clusters')
        df_param = ts.ds_to_indexed_dataframe(self.toposub.ds_param)
        logger.info(f'Variables used in clustering: {list(df_param.columns.values)}')

        df_param = ts.ds_to_indexed_dataframe(self.toposub.ds_param)
        df_nclusters = ts.search_number_of_clusters(df_param,
                                                    method=self.config.sampling.toposub.clustering_method,
                                                    cluster_range=cluster_range,
                                                    features=self.config.sampling.toposub.clustering_features,
                                                    scaler_type=scaler_type,
                                                    plot=plot)

        # print to console stats about
        logger.info(df_nclusters)

        return df_nclusters

    def extract_pts_param(self, method='nearest', **kwargs):
        """
        Function to use a list point as input rather than cluster centroids from DEM segmentation (topo_sub.py/self.clustering_dem()).

        Args:
            df (dataFrame):
            method (str): method of sampling
            **kwargs: pd.read_csv() parameters
        Returns:
        """
        if not os.path.isabs(self.config.sampling.points.csv_file):
            self.config.sampling.points.csv_file = self.config.project.directory / 'inputs'/'dem' / self.config.sampling.points.csv_file
        df_centroids = pd.read_csv(str(self.config.sampling.points.csv_file), **kwargs)
        if self.config.sampling.points.name_column:
            df_centroids['point_name'] = df_centroids[self.config.sampling.points.name_column].astype(str)
        else:
            df_centroids['point_name'] = df_centroids.index + 1
            n_digits = len(str(df_centroids.point_name.max()))
            df_centroids['point_name'] = df_centroids.point_name.astype(str).str.zfill(n_digits)

        df_centroids['point_ind'] = df_centroids.index + 1
        df_centroids = tp.extract_pts_param(df_centroids, self.toposub.ds_param,
                                            method=method)

        self.toposub.df_centroids = df_centroids


    def extract_topo_cluster_param(self):
        """
        Function to segment a DEM in clusters and retain only the centroids of each cluster.

        :return:

        TODO:
        - try to migrate most code of this function to topo_sub.py as a function itself segment_topo()
        """
        # ----------handle input----------
        mask_file = self.config.sampling.toposub.clustering_mask
        groups_file = self.config.sampling.toposub.clustering_groups

        # ----------proceed----------

        # variables of a previous clustering (ds_param.nc read from disk) are replaced, not used as cluster attributes
        self.toposub.ds_param = self.toposub.ds_param.drop_vars(
            ['cluster_labels', 'point_name', 'point_ind', 'mask', 'cluster_group'], errors='ignore')

        # read df param. Rows in map order (y, x), whatever the order of the dimensions of ds_param (it differs
        # between a dataset built from the DEM and one read from ds_param.nc): the mask, the groups and the cluster
        # maps below rely on it
        df_param = ts.ds_to_indexed_dataframe(self.toposub.ds_param, dim_order=['y', 'x'])

        # Auto-mask nodata pixels (e.g. from reprojected DEMs with non-rectangular valid regions)
        valid_elev = ~df_param['elevation'].isna()
        n_nodata = (~valid_elev).sum()
        if n_nodata > 0:
            logger.info(f'---> Auto-masking {n_nodata} nodata pixels from DEM')

        layers = dl.specs(self.config)
        # add mask and cluster feature
        if mask_file in [None, {}]:
            mask = valid_elev
        elif mask_file in layers:
            mask = (df_param[mask_file] == 1) & valid_elev
            logger.info(f'---> Only consider grid cells at 1 in the layer {mask_file}')
        else:
            if not os.path.isabs(mask_file):
                mask_file = Path(self.config.project.directory, mask_file)
                if not mask_file.exists():
                    raise ValueError(f'File {mask_file} does not exist.')

            # read mask TIFF
            ds_mask = xr.open_dataset(mask_file, engine='rasterio').band_data.isel(band=0).drop_vars('band').to_dataset()
            ds_mask = ds_mask.rename({'band_data': 'mask'})
            self.toposub.ds_param['mask'] = ds_mask.mask.drop_vars('spatial_ref')

            # check if bounds and resolution match
            if not ds_mask.rio.bounds() == self.toposub.ds_param.rio.bounds() or not ds_mask.rio.resolution() == self.toposub.ds_param.rio.resolution():

                str_bounds = f"mask bounds: {ds_mask.rio.bounds()} \t|\t dem bounds: {self.toposub.ds_param.rio.bounds()}"
                str_res = f"mask resolution: {ds_mask.rio.resolution()} \t|\t dem resolution: {self.toposub.ds_param.rio.resolution()}"

                raise ValueError(
                    f'The GeoTIFFS of the DEM and the MASK need to have the same bounds/resolution. \n{str_bounds}\n{str_res}')
            logger.info(f'---> Only consider grid cells inside mask ({Path(mask_file).name})')

            # get mask (combine with nodata auto-mask)
            mask = (ts.ds_to_indexed_dataframe(ds_mask, dim_order=['y', 'x'])['mask'] == 1) & valid_elev

        # add cluster groups. Groups can be landcover classes for instance
        if groups_file in [None, {}]:
            split_clustering = False
            df_param['cluster_group'] = 1
            groups = [1]
        elif groups_file in layers:
            split_clustering = True
            df_param['cluster_group'] = df_param[groups_file].astype(int)
            n_nodata = int(((df_param.cluster_group == dl.NODATA) & mask).sum())
            if n_nodata:
                logger.info(f'---> {n_nodata} cells without data in the layer {groups_file}: clustered as group '
                            f'{dl.NODATA}')
            logger.info(f'---> Clusters split by the classes of the layer {groups_file}')
        else:
            split_clustering = True
            if not os.path.isabs(groups_file):
                groups_file = Path(self.config.project.directory, groups_file)
                if not groups_file.exists():
                    raise ValueError(f'File {groups_file} does not exist.')

            # read cluster TIFF
            ds_group = xr.open_dataset(groups_file, engine='rasterio').band_data.isel(band=0).drop_vars('band').to_dataset()
            ds_group = ds_group.rename({'band_data': 'group'})

            # check if bounds and resolution match
            if not ds_group.rio.bounds() == self.toposub.ds_param.rio.bounds() or not ds_group.rio.resolution() == self.toposub.ds_param.rio.resolution():
                raise ValueError(
                    'The GeoTIFFS of the DEM and the MASK must have the same bounds/resolution. Please check.')

            # add cluster group
            df_param['cluster_group'] = ts.ds_to_indexed_dataframe(ds_group, dim_order=['y', 'x'])['group'].astype(int)

        # cells without a value of a layer used as clustering feature are not clustered
        feature_layers = [f for f in self.config.sampling.toposub.clustering_features if f in layers]
        if feature_layers:
            missing = df_param[feature_layers].isna().any(axis=1) & mask
            if missing.any():
                logger.warning(f'---> {int(missing.sum())} cells ({100 * missing.mean():.1f}%) have no value of '
                               f'{", ".join(feature_layers)}: not clustered (no point stands for them)')
                mask = mask & ~missing

        if split_clustering:
            # create group dataframe
            gr = df_param[mask].groupby('cluster_group').slope.count()
            df_group = pd.DataFrame(gr).rename(columns={'slope':'nPix'})

            group_weights_file = self.config.sampling.toposub.clustering_group_weights
            if group_weights_file not in [None, {}]:
                group_weights_file = Path(self.config.project.directory, group_weights_file)

            if group_weights_file not in [None, {}] and group_weights_file.is_file():
                gw = pd.read_csv(group_weights_file)
                wcol = 'weight' if 'weight' in gw.columns else 'weights'
                if not np.isclose(gw[wcol].sum(), 1):
                    raise ValueError(f'The group weights in {group_weights_file.name} must sum to 1 (sum={gw[wcol].sum()})')
                missing = set(df_group.index) - set(gw.group)
                if missing:
                    raise ValueError(f'Groups {sorted(missing)} have no weight in {group_weights_file.name}')
                df_group['weights'] = gw.set_index('group')[wcol].loc[df_group.index].values
            else:
                df_group['weights'] = df_group.nPix / df_group.nPix.sum()
            df_group['n_clusters'] = np.ceil(self.config.sampling.toposub.n_clusters * df_group.weights).astype(int)
            groups = list(df_group.index)

            logger.info(f'---> Split clustering into {len(groups)} groups.')

        # ----------cluster per group----------
        self.toposub.df_centroids = pd.DataFrame()
        i_clusters = 0

        for group in groups:
            if split_clustering:
                logger.info(f'cluster group: {group}')
                n_clusters = int(df_group.loc[group].n_clusters)
            else:
                n_clusters = self.config.sampling.toposub.n_clusters
            subset_mask = mask & (df_param.cluster_group == group)

            # add here check in case a group bleed over the mask. 
            if subset_mask.sum() > 0:
                df_subset = df_param[subset_mask]

                df_scaled, scaler = ts.scale_df(df_subset, features=self.config.sampling.toposub.clustering_features)
                if self.config.sampling.toposub.clustering_method.lower() == 'kmean':
                    df_centroids, _, cluster_labels = ts.kmeans_clustering(
                        df_scaled,
                        features=self.config.sampling.toposub.clustering_features,
                        n_clusters=n_clusters,
                        seed=self.config.sampling.toposub.random_seed)
                elif self.config.sampling.toposub.clustering_method.lower() == 'minibatchkmean':
                    df_centroids, _, cluster_labels = ts.minibatch_kmeans_clustering(
                        df_scaled,
                        n_clusters=n_clusters,
                        features=self.config.sampling.toposub.clustering_features,
                        n_cores=self.config.project.parallelization.setting.multicore.CPU_cores,
                        seed=self.config.sampling.toposub.random_seed)
                else:
                    raise ValueError(
                        'ERROR: {} clustering method not available'.format(self.config.sampling.toposub.clustering_method))

                df_centroids = ts.inverse_scale_df(df_centroids, scaler,
                                                   features=self.config.sampling.toposub.clustering_features)

                # re-number cluster labels
                df_param.loc[subset_mask, 'cluster_labels'] = cluster_labels + i_clusters
                df_centroids.index = df_centroids.index + i_clusters

                # merge df centroids
                self.toposub.df_centroids = pd.concat([self.toposub.df_centroids, df_centroids])

                # update total clusters
                i_clusters += n_clusters
            else:
                logger.info(f"---> Group {group} is not fully within masked area")

        if not split_clustering:
            # drop cluster_group
            df_param = df_param.drop(columns=['cluster_group'])

        # clusters without pixels represent no terrain: k-means can leave some empty (MiniBatchKMeans with many
        # clusters for the pixels, a group with fewer pixels than its share of clusters). They are dropped and the
        # labels renumbered 0..n-1, so that each point is the centroid of the pixels mapped to it
        used = np.sort(df_param['cluster_labels'].dropna().unique()).astype(int)
        n_empty = len(self.toposub.df_centroids) - used.size
        if n_empty:
            logger.warning(f'---> {n_empty} of {len(self.toposub.df_centroids)} clusters have no pixel (fewer '
                           f'distinct terrain types than clusters): dropped, {used.size} points remain')
        self.toposub.df_centroids = self.toposub.df_centroids.loc[used].reset_index(drop=True)
        df_param['cluster_labels'] = df_param['cluster_labels'].map(pd.Series(np.arange(used.size), index=used))
        if split_clustering:
            logger.info(f'-----> Created in total {used.size} clusters in {len(groups)} groups.')

        # variables not used as clustering predictors: means of the pixels of each cluster
        flist = list(self.config.sampling.toposub.clustering_features.keys()) + ['cluster_labels']
        tmp = df_param.groupby('cluster_labels').mean()
        tmp.index = tmp.index.astype(int)
        if 'aspect' in tmp.columns:
            # aspect is an angle in [0, 2pi) with 0 = south: use the circular mean. An arithmetic mean gives ~pi
            # (north-facing) for south-facing clusters made of pixels on both sides of due south.
            circ = pd.DataFrame({'s': np.sin(df_param.aspect), 'c': np.cos(df_param.aspect),
                                 'cluster_labels': df_param.cluster_labels}).groupby('cluster_labels').mean()
            circ.index = circ.index.astype(int)
            tmp['aspect'] = np.mod(np.arctan2(circ.s, circ.c), 2 * np.pi)
        for var in df_param.drop(columns=[c for c in flist if c in df_param.columns]).columns:
            self.toposub.df_centroids[var] = tmp[var]
        self.toposub.df_centroids['cluster_labels'] = tmp.index.values.astype(int)
        n_digits = len(str(self.toposub.df_centroids.cluster_labels.max()))
        self.toposub.df_centroids['point_name'] = self.toposub.df_centroids.cluster_labels.astype(int).astype(str).str.zfill(n_digits)
        self.toposub.df_centroids['point_ind'] = self.toposub.df_centroids.cluster_labels.astype(int)
        if df_param.cluster_labels.isnull().values.any():
            valid = ~df_param.cluster_labels.isnull()
            df_param['point_name'] = '-9999'
            # .loc on the frame: chained assignment (df[col].loc[...] = ...) does nothing with pandas >= 3
            df_param.loc[valid, 'point_name'] = df_param.cluster_labels[valid].astype(int).astype(str).str.zfill(n_digits)
            df_param['point_ind'] = df_param.point_name.astype(int)
        else:
            df_param['point_name'] = df_param.cluster_labels.astype(int).astype(str).str.zfill(n_digits)
            df_param['point_ind'] = df_param.cluster_labels.astype(int)

        # Build the final cluster map
        shape = (self.toposub.ds_param.sizes['y'], self.toposub.ds_param.sizes['x'])
        self.toposub.ds_param['cluster_labels'] = (["y", "x"], np.reshape(df_param.point_name.to_numpy(), shape, order='C'))
        self.toposub.ds_param['point_name'] = (["y", "x"], np.reshape(df_param.point_name.to_numpy(), shape, order='C'))
        self.toposub.ds_param['point_ind'] = (["y", "x"], np.reshape(df_param.point_ind.to_numpy(), shape, order='C'))
        if split_clustering:
            self.toposub.ds_param['cluster_group'] = (["y", "x"], np.reshape(df_param.cluster_group.to_numpy(), shape, order='C'))

        # update file
        fname = self.config.outputs.path / self.config.outputs.file.ds_param
        te.to_netcdf(self.toposub.ds_param, fname=fname)


    def extract_topo_param(self):
        """
        Points of the project (sampling.method): cluster centroids (toposub), points of a csv file (points) or all
        DEM cells (grid), with their DEM parameters, in outputs/df_centroids.pck. An existing file is reused if it
        was made with the same sampling settings, DEM parameters and input files, and recomputed otherwise.
        """
        fname = self.config.outputs.path / self.config.outputs.file.df_centroids
        expected = self._expected('sampling')
        if self._reuse(fname, self._saved('sampling'), expected):
            self.toposub.df_centroids = pd.read_pickle(fname)
            if self._layer_values():
                # a layer the clustering does not use changed: its values in the points, not the points
                self.toposub.df_centroids.to_pickle(fname)
                logger.info(f'---> Layer values of the points updated in {fname.name}')
        else:
            if self.config.sampling.method.lower() in ['points', 'point']:
                self.extract_pts_param()
                # if self.config.sampling.points.ID_col:
                #     self.config.sampling.pt_names = list(
                #         self.toposub.df_centroids[self.config.sampling.points.ID_col])
            elif self.config.sampling.method.lower() in ['toposub', 'cluster', 'clusters']:
                self.extract_topo_cluster_param()
            elif self.config.sampling.method == 'grid':
                self.toposub.df_centroids = ts.ds_to_indexed_dataframe(self.toposub.ds_param)
                self.toposub.df_centroids['point_name'] = self.toposub.df_centroids.index

            else:
                raise ValueError('ERROR: Extraction method not available')

            self.toposub.df_centroids['lon'], self.toposub.df_centroids['lat'] = tp.convert_epsg_pts(
                self.toposub.df_centroids.x,
                self.toposub.df_centroids.y,
                self.config.dem.epsg,
                4326)

            self._layer_values()
            # Store dataframe to pickle, with its provenance (pandas keeps DataFrame.attrs in the pickle)
            self.toposub.df_centroids.attrs[pv.ATTR] = pv.dumps(expected)
            self.toposub.df_centroids.to_pickle(fname)
            logger.info(f'---> Centroids file {self.config.outputs.file.df_centroids} saved')
            self._note_output('sampling')

    MEMBERSHIPS = 'memberships.nc'

    def _fuzzy(self):
        """Whether the clusters are mapped onto the DEM by fuzzy membership (sampling.toposub.mapping)."""
        t = self.config.sampling.toposub
        return self._is_toposub() and str(t.mapping or 'crisp').lower() == 'fuzzy'

    def _is_toposub(self):
        return str(self.config.sampling.method).lower() in ('toposub', 'cluster', 'clusters')

    def memberships(self, exponent=None, neighbours=None):
        """
        Fuzzy membership of the DEM cells to the clusters (topo_sub.fuzzy_memberships): for each cell, the point_ind
        of its nearest clusters in the feature space of the clustering, and weights summing to 1. Kept in
        outputs/memberships.nc, computed again when the clusters, the features, the exponent or the number of
        neighbours change; never part of the clusters, so changing them recomputes nothing else.

        Args:
            exponent (float): fuzzy exponent M > 1. Default sampling.toposub.fuzzy_exponent (1.4)
            neighbours (int): clusters per cell. Default sampling.toposub.fuzzy_neighbours (8)

        Returns:
            dataset: member_ind and member_weight (y, x, neighbour)
        """
        if not self._is_toposub():
            raise ValueError('Fuzzy memberships are for clusters (sampling.method: toposub)')
        t = self.config.sampling.toposub
        settings = {'exponent': float(exponent or t.fuzzy_exponent or 1.4),
                    'neighbours': int(neighbours or t.fuzzy_neighbours or 8),
                    'features': dict(t.clustering_features)}
        if not self._output_path('sampling').is_file():
            raise FileNotFoundError('No clusters yet: run the sampling step first (mp.run(until=\'sampling\'))')
        expected = pv.record('memberships', settings, {'sampling': pv.signature(self._saved('sampling'))})
        fname = self.config.outputs.path / self.MEMBERSHIPS
        if fname.is_file():
            with xr.open_dataset(fname) as ds:
                if pv.same(pv.loads(ds.attrs.get(pv.ATTR)), expected):
                    return ds.load()
        logger.info(f'---> Fuzzy memberships of the cells (M = {settings["exponent"]}, '
                    f'{settings["neighbours"]} clusters per cell)')
        ind, wt = ts.fuzzy_memberships(self.terrain, self.points, settings['features'],
                                       exponent=settings['exponent'], neighbours=settings['neighbours'])
        ds = xr.Dataset({'member_ind': (('y', 'x', 'neighbour'), ind), 'member_weight': (('y', 'x', 'neighbour'), wt)},
                        coords={'y': self.terrain.y, 'x': self.terrain.x},
                        attrs={pv.ATTR: pv.dumps(expected),
                               'description': 'fuzzy membership of the DEM cells to the clusters: point_ind of the '
                                              'nearest clusters and weights (Fiddes and Gruber, 2012)'})
        ds['member_ind'].attrs = {'long_name': 'point_ind of the cluster', 'missing': -1}
        ds['member_weight'].attrs = {'long_name': 'weight of the cluster in the cell', 'units': '1'}
        tmp = fname.with_name(fname.name + '.part')
        ds.to_netcdf(tmp, encoding={v: {'zlib': True, 'complevel': 4} for v in ds.data_vars})
        os.replace(tmp, fname)
        return ds

    def to_grid(self, data, mapping=None):
        """
        Values of the clusters on the DEM grid: crisp, each cell takes the value of its cluster, or fuzzy, the
        weighted mean of its nearest clusters (memberships()), as sampling.toposub.mapping says or mapping.

        Args:
            data: values of the points: a DataArray with a point_name dimension (other dimensions are kept, e.g. a
                few time steps), a pandas Series indexed by point name, or the name of a variable of the downscaled
                store (its mean over the period)
            mapping (str): 'crisp' or 'fuzzy'. Default sampling.toposub.mapping

        Returns:
            DataArray: (other dimensions, y, x), NaN outside the clustered cells

        Example:

        ```python
        mp.to_grid('t')                                             # mean air temperature
        mp.to_grid(mp.downscaled.SW.sel(time='2018-11-10 12:00'))   # shortwave at noon
        mp.to_grid(mp.downscaled.tp.sum('time'), mapping='crisp')   # total precipitation, cluster by cluster
        ```
        """
        if not self._is_toposub():
            raise ValueError('to_grid maps clusters onto the DEM (sampling.method: toposub)')
        mapping = str(mapping or self.config.sampling.toposub.mapping or 'crisp').lower()
        if mapping not in ('crisp', 'fuzzy'):
            raise ValueError(f'mapping {mapping!r}: crisp or fuzzy')
        pts = self.points
        names = pts.point_name.astype(str).values
        if isinstance(data, str):
            data = self.downscaled[data].mean('time')
        elif isinstance(data, pd.Series):
            data = xr.DataArray(data.values, dims='point_name', coords={'point_name': data.index.astype(str)})
        if 'point_name' not in data.dims:
            raise ValueError(f'data needs a point_name dimension, not {data.dims}')
        data = data.assign_coords(point_name=[str(p) for p in data.point_name.values]).sel(point_name=names)
        other = [d for d in data.dims if d != 'point_name']
        values = np.asarray(data.transpose('point_name', *other).values, dtype='float64').reshape(len(names), -1)
        lut = np.full(int(pts.point_ind.max()) + 2, -1, dtype='int64')
        lut[pts.point_ind.astype(int).values] = np.arange(len(names))

        def rows(ind):
            ind = np.asarray(ind)
            ok = np.isfinite(ind.astype('float64')) & (ind >= 0) & (ind < lut.size - 1)
            return np.where(ok, lut[np.where(ok, ind, -1).astype('int64')], -1)

        ds = self.terrain
        if mapping == 'crisp':
            r = rows(ds['point_ind'].transpose('y', 'x').values)
            out = np.where((r >= 0)[..., None], values[np.maximum(r, 0)], np.nan)
        else:
            m = self.memberships()
            r = rows(m.member_ind.values)
            w = m.member_weight.values.astype('float64')
            num = np.zeros(r.shape[:2] + (values.shape[1],))
            den = np.zeros_like(num)
            for j in range(r.shape[2]):
                v = np.where((r[..., j] >= 0)[..., None], values[np.maximum(r[..., j], 0)], np.nan)
                ok = np.isfinite(v)
                num += np.where(ok, v, 0.) * w[..., j, None]
                den += ok * w[..., j, None]
            with np.errstate(invalid='ignore', divide='ignore'):
                out = np.where(den > 0, num / den, np.nan)
        out = out.reshape(out.shape[:2] + tuple(data.sizes[d] for d in other))
        grid = xr.DataArray(out, dims=('y', 'x', *other), coords={'y': ds.y, 'x': ds.x,
                            **{c: data[c] for c in data.coords if c != 'point_name' and
                               set(data[c].dims) <= set(other)}},
                            name=data.name, attrs={**data.attrs, 'mapping': mapping})
        return grid.transpose(*other, 'y', 'x')

    def _layer_values(self):
        """
        Values of the layers of ds_param (dem.layers) in the points: the most frequent class of a cluster and its share
        (<name>_share), or the mean of its cells; the value of the cell of a point. Columns of layers no longer in
        ds_param are dropped. Returns whether the points changed.
        """
        df, ds = self.toposub.df_centroids, self.toposub.ds_param
        if df is None or ds is None:
            return False
        names = [v for v in ds.data_vars if ds[v].attrs.get('layer_kind') in dl.KINDS]
        old = [c for c in df.columns if df.attrs.get('layers') and c in df.attrs['layers']]
        if not names and not old:
            return False
        by_cluster = self.config.sampling.method.lower() in ('toposub', 'cluster', 'clusters') and 'point_ind' in ds
        new = dl.point_values(ds, df, names, by_cluster) if names else pd.DataFrame(index=df.index)
        before = df[old] if old else pd.DataFrame(index=df.index)
        if list(before.columns) == list(new.columns) and before.equals(new):
            return False
        attrs = dict(df.attrs)
        df = df.drop(columns=old + [c for c in new.columns if c in df.columns])
        df = pd.concat([df, new], axis=1)
        df.attrs = {**attrs, 'layers': list(new.columns)}
        self.toposub.df_centroids = df
        return True

    def _accumulation_window(self, default=None):
        """
        Radiation accumulation window of the climate forcing: climate.<source>.accumulation_window, else the hours the
        accumulated fields of the climate store cover per time step (topo_scale_zarr.accumulation), else default.
        """
        window = self.config.climate[self.config.project.climate].accumulation_window
        if window or default is None:
            return window
        try:
            with xr.open_zarr(str(self._climate_store())) as era:
                tstep_h = int(pd.Timedelta(self.config.climate[self.config.project.climate].timestep)
                              / pd.Timedelta('1h'))
                return f'{tz.accumulation(era.time.values, era.attrs, tstep_h)[1]}h'
        except (OSError, ValueError, KeyError, FileNotFoundError):
            return default

    @staticmethod
    def _warn_old_solar_file(ds_solar, fname):
        if 'solar_geometry_time_offset' not in ds_solar.attrs:
            logger.warning(f'{fname} was computed at the time stamps, not at the centre of the radiation '
                  'accumulation window (SW then lags the sun by ~30 min). Delete it to recompute it.')
        elif 'solar_constant' not in ds_solar.attrs:
            logger.warning(f'{fname} was computed by an older version (SWtoa at the window centre, without the '
                  'Earth-Sun distance, angles quantized to 10 bits). Delete it to recompute it.')

    def _solar_geometry(self, start, end, fname):
        return sg.get_solar_geom(self.toposub.df_centroids,
                                 start,
                                 end,
                                 self.config.climate[self.config.project.climate].timestep,
                                 sr_epsg=str(self.config.dem.epsg),
                                 fname=fname,
                                 project_ouput=self.config.outputs.path,
                                 method_solar=self.config.dem.solar_position_method,
                                 accumulation_window=self._accumulation_window(default='1h'),
                                 solar_constant=self.config.toposcale.solar_constant,
                                 n_substeps=self.config.toposcale.solar_substeps)

    def compute_solar_geometry(self, save=None):
        """
        Solar geometry of the points for the project period, saved to outputs/ds_solar.nc (or loaded if the file
        exists) and kept as self.ds_solar.

        The downscaling does not need it: it computes the solar geometry of each block of points and time steps when
        it downscales the block. The file is only written when save is True or toposcale.save_solar_geometry is
        true, for plots and analysis; it holds (points x time steps) values and can be large.

        Args:
            save (bool): write (or load) the file. Default: toposcale.save_solar_geometry (false)
        """
        if save is None:
            save = bool(self.config.toposcale.save_solar_geometry)
        if not save:
            logger.info('---> Solar geometry: computed block by block during the downscaling '
                        '(set toposcale.save_solar_geometry: true to also save ds_solar.nc)')
            return
        fname = self.config.outputs.path / self.config.outputs.file.ds_solar
        if fname.is_file():
            self.ds_solar = xr.open_dataset(fname, chunks='auto', engine='h5netcdf')
            logger.info(f'---> Solar file {self.config.outputs.file.ds_solar} exists and loaded')
            self._warn_old_solar_file(self.ds_solar, fname.name)
        else:
            self.ds_solar = self._solar_geometry(self.config.project.start, self.config.project.end,
                                                 self.config.outputs.file.ds_solar)

    def compute_horizon(self):
        """
        Horizon angles of the points (df_centroids), every dem.horizon_increments degrees, along straight rays
        from each point (topo_param.compute_horizon_points). Saved to outputs/da_horizon.nc and as the columns
        hori_azi_<azimuth> of df_centroids. An existing horizon file is reused if it was made from the same DEM,
        points and increment (or, for a file of an earlier version, if it holds these points), and recomputed
        otherwise.
        """
        if not self.needs.horizons:
            logger.info('---> Horizons not needed by the target variables (no shortwave): skipped')
            return
        self._prepare_dem()
        df = self.toposub.df_centroids
        if df is None:
            raise ValueError('Horizons are computed at the points: run extract_topo_param() first')
        fname = self.config.outputs.path / self.config.outputs.file.da_horizon
        expected = self._expected('horizons')

        def load():
            with xr.open_dataarray(fname, engine='h5netcdf') as d:
                return d.load()

        if self._reuse(fname, self._saved('horizons'), expected,
                       reuse_unknown=lambda: tu.horizon_matches_points(load(), df)):
            da = load()
        else:
            da = tp.compute_horizon_points(self.config.dem.filepath, df, self.config.dem.horizon_increments,
                                           fname=self.config.outputs.file.da_horizon,
                                           output_directory=self.config.outputs.path,
                                           n_threads=self.config.project.parallelization.setting.multicore.CPU_cores,
                                           attrs={pv.ATTR: pv.dumps(expected)})
            self._note_output('horizons')
        self.da_horizon = da

        hp = tu.horizon_at_points(da, df)
        for az in hp.azimuth.values:
            df['hori_azi_' + str(az)] = hp.sel(azimuth=az).values
        # update df_centroid file with horizons angle
        df.to_pickle(self.config.outputs.path / self.config.outputs.file.df_centroids)
        logger.info(f'---> Centroids file {self.config.outputs.file.df_centroids} updated with horizons')

    def downscale_climate(self):
        """
        Downscale the climate forcing to the points, into the zarr store outputs/downscaled/<zarr_store>
        (topo_scale_zarr.ClimateDownscaler).

        The store is computed again when the points, horizons, DEM parameters, the variables or grid of the climate
        store, or the settings (climate and toposcale sections, outputs.variables) changed. Otherwise only the time
        steps of the project period that are not in the store yet (a later project.end), or whose climate data were
        written again since (ERA5T days fetched again by get_era5()), are computed: the rest of the store is kept.
        A run stopped half way resumes where it stopped.
        """
        self._prepare_dem()
        store = self._output_path('downscaling')
        self._climate_store()             # converted or rebuilt first: its signature is an input of the step
        plan = self._downscaling_plan()
        if plan.mode == 'none':
            logger.info(f'---> {store.name} up to date: reused')
            self._set('downscaling', None)
            self._get('downscaling')
            return
        if plan.mode == 'full' and store.exists():
            logger.info(f'---> {store.name} out of date ({"; ".join(plan.reasons)}): recomputing')
            shutil.rmtree(store)
        elif plan.mode == 'steps':
            logger.info(f'---> {store.name}: {"; ".join(plan.reasons)}: downscaling these time steps')
        self._downscale_zarr(self.config.outputs.downscaled, plan)
        self._note_output('downscaling')
        self._set('downscaling', None)
        self._get('downscaling')

        # remove tmp directories
        if self.config.clean_up.rm_tmp_dirs:
            self._remove_tmp_dirs()

        # optional physics-consistency checks (config: toposcale.physics_checks: true | 'warning' | 'error')
        checks = self.config.toposcale.physics_checks
        if checks:
            self.check_physics(strict=checks if checks in ['warning', 'error'] else False)

    def _remove_tmp_dirs(self):
        # an absolute climate path (shared archive) has no tmp directory of the project
        for tmp in [self.config.outputs.tmp_path, self.config.climate.tmp_path]:
            if tmp not in [None, {}]:
                shutil.rmtree(tmp, ignore_errors=True)

    def _downscaled_store_name(self):
        return self.config.outputs.file.zarr_store

    def _climate_store(self):
        """
        Path of the climate zarr store. A store written by get_era5() must cover the project period without gaps.
        Otherwise the store is converted from the netcdf files of the climate folder when missing, or when it does
        not cover the project period.
        """
        name = self.config.climate[self.config.project.climate].zarr_store
        store = self.config.climate.path / name
        if store.exists():
            needs = self.needs
            gaps = es.store_gaps(store, self.config.project.start, self.config.project.end, needs.plev + needs.surf)
            if gaps:
                raise ValueError(f'{name} lacks {", ".join(gaps)} of the project period. Run mp.get_era5() again: '
                                 f'it fetches only what is missing')
            if gaps is not None:
                return store
        nc_dir = fe.climate_netcdf_dir(self.config.climate.path)
        rebuild = not store.exists()
        if store.exists() and list(nc_dir.glob('PLEV_*.nc')):
            # rebuild a store that does not cover the project period, e.g. after downloading more years
            times = pd.DatetimeIndex(xr.open_zarr(str(store)).time.values)
            start = pd.to_datetime(self.config.project.start)
            end = pd.to_datetime(self.config.project.end) + pd.Timedelta('1D') - pd.Timedelta('1h')
            rebuild = times.min() > start or times.max() < end
            if rebuild:
                logger.info(f'---> {name} covers {times.min()} to {times.max()}, not the project period: rebuilding it')
        if rebuild:
            logger.info(f'---> Converting the netcdf files of {nc_dir} to {name}')
            fe.netcdf_to_zarr(path_to_netcdfs=nc_dir, zarrout=store)
        return store

    def _downscale_zarr(self, downscaled_dir, plan=None):
        """
        Downscale the points from the climate zarr store into the zarr store of downscaled points: all of the
        project period into a new store (plan None or full), or the time steps of plan.todo into the existing store.
        """
        needs = self.needs
        df = self.toposub.df_centroids
        surface = se.setup(df, self.config.toposcale.surface_effect, self.config.dem.filepath, self.config.dem.epsg)
        wind = wnd.setup(df, self.config.toposcale.wind_downscaling, getattr(self.toposub, 'ds_param', None),
                         per_cluster=self.config.sampling.method.lower() in ('toposub', 'cluster', 'clusters'),
                         surface=surface)
        if (surface is not None and surface.get('weight') is not None) or \
                (wind is not None and wind.get('terrain', 'none') != 'none'):
            df.to_pickle(self.config.outputs.path / self.config.outputs.file.df_centroids)
        point_block, time_block = self.config.toposcale.point_block, self.config.toposcale.time_block
        span = None
        if plan is not None:
            todo = np.flatnonzero(plan.todo)
            span = slice(int(todo[0]), int(todo[-1]) + 1) if plan.mode == 'steps' else slice(0, plan.axis.size)
            if plan.mode == 'steps':
                store = downscaled_dir / self._downscaled_store_name()
                tz.extend_store(store, plan.axis)
                # the shards of the existing store: each thread writes its own
                point_block, time_block = tz.store_layout(store)
        cda = tz.ClimateDownscaler(
            era5_zarr_path=self._climate_store(),
            output_path=downscaled_dir,
            df_centroids=self.toposub.df_centroids,
            da_horizon=self.da_horizon if needs.horizons else None,
            ds_solar=None,
            target_EPSG=self.config.dem.epsg,
            start_date=self.config.project.start,
            end_date=self.config.project.end,
            times=None if plan is None else plan.axis[span],
            time_offset=0 if plan is None else span.start,
            tstep=self.config.climate[self.config.project.climate].timestep,
            varout=needs.targets,
            interp_method=self.config.toposcale.interpolation_method,
            lw_terrain_flag=self.config.toposcale.LW_terrain_contribution,
            precip_lapse_rate_flag=self.config.climate.precip_lapse_rate,
            store_name=self._downscaled_store_name(),
            precip_lapse_rate_max_factor=self.config.climate.precip_lapse_rate_max_factor,
            point_block=point_block,
            time_block=time_block,
            surface_effect=surface,
            shading_substeps=self.config.toposcale.solar_substeps,
            accumulation_window=self._accumulation_window(),
            solar_substeps=self.config.toposcale.solar_substeps,
            solar_method=self.config.dem.solar_position_method,
            solar_constant=self.config.toposcale.solar_constant,
            direct_diffuse=self.config.toposcale.direct_diffuse,
            lw_terrain_temperature=self.config.toposcale.LW_terrain_temperature,
            diffuse_model=self.config.toposcale.diffuse_model,
            terrain_albedo=self.config.toposcale.SW_terrain_albedo,
            wind=wind,
            precip_phase=dict(self.config.toposcale.precip_phase or {}))
        n_core = self.config.project.parallelization.setting.multicore.CPU_cores
        if plan is None:
            return cda.downscale(n_core=n_core)
        store = cda.store
        if plan.mode == 'full':
            cda.setup_output_store()
            pv.write_zarr_attr(store, self._expected('downscaling'))
        self._write_time_steps(store, plan)

        def written(t0, t1):          # time steps t0:t1 of the block are in the store, for all points
            i0, i1 = span.start + t0, span.start + t1
            plan.done[i0:i1] = True
            plan.stamps[i0:i1] = plan.now[i0:i1]
            self._write_time_steps(store, plan)

        return cda.downscale(n_core=n_core, steps=plan.todo[span], create=False, on_block=written)

    @staticmethod
    def _write_time_steps(store, plan):
        pv.write_zarr_attr(store, {'time0': str(plan.axis[0]), 'steps': pv.encode_steps(plan.done, plan.stamps)},
                           key=pv.TIME_STEPS)

    def _project_times(self):
        """Time steps of the project period."""
        c = self.config
        return pd.date_range(c.project.start, pd.Timestamp(c.project.end) + pd.Timedelta('1D'),
                             freq=c.climate[c.project.climate].timestep, inclusive='left')

    def _downscaling_plan(self):
        """
        What downscale_climate() has to compute.

        Returns:
            namespace: mode ('full': a new store, 'steps': some time steps of the store, 'none'), reasons (what
                changed), axis (time steps of the store after the run), todo (time steps of axis to compute), done
                and stamps (time steps of axis in the store, and the write stamps of the climate data they were
                computed from), now (write stamps of the climate data now)
        """
        c = self.config
        store = self._output_path('downscaling')
        times = self._project_times()
        climate = c.climate.path / c.climate[c.project.climate].zarr_store

        era5 = self.needs.plev + self.needs.surf

        def stamps_of(t):
            return es.written_stamps(climate, t, era5) if climate.exists() else np.zeros(len(t), dtype='uint64')

        def plan(mode, reasons, axis=times, done=None, stamps=None, todo=None, now=None):
            n = len(axis)
            return SimpleNamespace(mode=mode, reasons=reasons, axis=axis,
                                   done=np.zeros(n, bool) if done is None else done,
                                   stamps=np.zeros(n, 'uint64') if stamps is None else stamps,
                                   todo=np.ones(n, bool) if todo is None else todo,
                                   now=stamps_of(axis) if now is None else now)

        if not store.exists():
            return plan('full', ['missing'])
        saved = self._saved('downscaling')
        diff = pv.changes(saved, self._expected('downscaling'))
        if diff is None:
            return plan('full', ['made by an earlier version'])
        if diff:
            return plan('full', diff)
        with xr.open_zarr(str(store)) as ds:
            stored = pd.DatetimeIndex(ds.time.values)
        step = pd.Timedelta(c.climate[c.project.climate].timestep)
        if times[0] < stored[0] or (times[0] - stored[0]) % step:
            return plan('full', [f'the project starts on {times[0]}, before the store ({stored[0]})'])
        axis = stored
        if times[-1] > stored[-1]:
            axis = stored.append(pd.date_range(stored[-1] + step, times[-1], freq=step))
        status = pv.read_zarr_attr(store, pv.TIME_STEPS) or {}
        if status.get('time0') == str(stored[0]):
            done, stamps = pv.decode_steps(status.get('steps'), axis.size)
            done[stored.size:] = False
        else:
            done, stamps = np.zeros(axis.size, bool), np.zeros(axis.size, 'uint64')
        idx = axis.get_indexer(times)
        now = stamps.copy()
        now[idx] = stamps_of(times)
        missing = ~done[idx]
        changed = done[idx] & (stamps[idx] != now[idx])
        todo = np.zeros(axis.size, bool)
        todo[idx[missing | changed]] = True
        reasons = []
        for mask, what in [(missing, 'not downscaled yet'), (changed, 'with climate data written again since')]:
            if mask.any():
                reasons.append(f'{int(mask.sum())} time steps {what} ({times[mask][0]} to {times[mask][-1]})')
        return plan('steps' if todo.any() else 'none', reasons, axis, done, stamps, todo, now)

    def check_physics(self, strict=False, snow_partition_method=None, fname='physics_checks.csv', points=None):
        """
        Run physics-consistency checks on the downscaled outputs (see topo_checks.py) and save the report to csv.

        Args:
            strict (bool or str): False to only report; True or 'error' to raise on errors; 'warning' to raise on
                warnings too
            snow_partition_method (str or list): partition method(s) to probe, e.g. 'continuous'
            fname (str): report file name, written to the outputs directory
            points (list): optional subset of point_name to check

        Returns:
            dataframe: report with one row per check and variable
        """
        ds_down = getattr(self, 'downscaled_pts', None)
        if ds_down is None:
            ds_down = tu.open_downscaled_store(self.config.outputs.downscaled / self._downscaled_store_name())
        report = tc.run_all_checks(ds_down,
                                   ds_solar=self.ds_solar,
                                   df_centroids=self.toposub.df_centroids,
                                   ds_param=self.toposub.ds_param,
                                   snow_partition_method=snow_partition_method,
                                   points=points,
                                   epsg=getattr(self.config.dem, 'epsg', None))
        report.to_csv(self.config.outputs.path / fname, index=False)
        logger.info(tc.summarize(report, min_status='warning'))
        logger.info(f'---> Physics-consistency report saved to {fname}')
        if strict:
            tc.raise_on_failure(report, level='error' if strict is True else strict)
        return report

    def get_era5(self):
        """Fetch the ERA5 of the project period and extent into the climate store (only what is missing)."""
        self._prepare_dem()
        self.era5_obj.go_fetch(surf_plev='all')


    def get_era5_snowmapper(self, surf_plev, lastday):
        """
        Funtion to call fetching of ERA5 data
        TODO:
        - merge monthly data into one file (cdo?)- this creates massive slow down!
        """
        self._prepare_dem()
        lonW = self.config.project.extent.get('lonW') - 0.4
        lonE = self.config.project.extent.get('lonE') + 0.4
        latN = self.config.project.extent.get('latN') + 0.4
        latS = self.config.project.extent.get('latS') - 0.4


        # if keyword exists in config set out_format to value or default to netcdf
        if self.config.climate[self.config.project.climate].output_format:
            output_format = self.config.climate[self.config.project.climate].output_format
        # else set realtime to False
        else:
            output_format = 'netcdf'

        if surf_plev == 'surf':
            # retreive ERA5 surface data
            fe.era5_request_surf_snowmapper(
                lastday,
                latN, latS, lonE, lonW,
                self.config.climate.path,
                output_format=output_format
            )

        if surf_plev == 'plev':            
            # retrieve era5 plevels
            fe.era5_request_plev_snowmapper(
                lastday,
                latN, latS, lonE, lonW,
                self.config.climate.path,
                plevels=self.config.climate[self.config.project.climate].plevels,
                output_format=output_format
            )

    def get_lastday(self):
        lastday = fe.return_last_fullday()
        return(lastday)

    def unzip_file(self, filepath):
        fe.unzip_file(filepath)

    def remap_netcdf(self, filepath, file_type):
        fe.remap_CDSbeta(filepath, file_type)

    def get_ifs_forecast(self):
        # run openData script here
        logger.info("doing forecast stuff here")

    def get_WMO_observations(self):
        """
        Function to download and parse in-situ data from WMO database
        """
        lonW = self.config.project.extent.get('lonW') - 0.4
        lonE = self.config.project.extent.get('lonE') + 0.4
        latN = self.config.project.extent.get('latN') + 0.4
        latS = self.config.project.extent.get('latS') - 0.4

        df = pd.DataFrame()
        df['dates'] = pd.date_range(self.config.project.start,
                                    self.config.project.end, freq='M')
        df['month'] = df.dates.dt.month
        df['year'] = df.dates.dt.year

        bbox = [latS, lonW, latN, lonE]
        for year in df.year.unique():
            # API only accept one year request
            tpo.fetch_WMO_insitu_observations(years=year,
                                              months=list(df.month.unique().astype(str)),
                                              bbox=bbox)
        tpo.parse_WMO_insitu_observations()


    def _setup_logging(self):
        """
        Messages to the terminal (project.verbose: True by default, False for warnings and errors only, or a level
        name such as 'debug') and to a log file (project.log_file: True by default for
        outputs/logs/topopyscale_<date>.log, a path, or False). Python warnings go to both.
        """
        verbose = self.config.project.verbose
        verbose = True if verbose is None else verbose
        log_file = self.config.project.log_file
        if log_file is None or log_file is True:
            log_file = self.config.outputs.path / 'logs' / f'topopyscale_{datetime.now():%Y%m%d_%H%M%S}.log'
        elif log_file:
            log_file = Path(log_file)
            if not log_file.is_absolute():
                log_file = self.config.project.directory / log_file
        else:
            log_file = None
        log_file = tps_log.setup(verbose=verbose, logfile=log_file, capture_warnings=True)
        if log_file:
            logger.info(f'---> Log written to {log_file}')
        return log_file

    def _export_jobs(self):
        """Processes writing export files: project.parallelization CPU_cores."""
        return self.config.project.parallelization.setting.multicore.CPU_cores

    def to_cryogrid(self, fname_format='Cryogrid_pt_*.nc', precip_partition='continuous'):
        """
        wrapper function to export toposcale output to cryosgrid format from TopoClass
        
        Args:
            fname_format (str): filename format. point_name is inserted where * is

        """
        path = self.config.outputs.path
        if 'cluster_labels' in self.toposub.ds_param.keys():
            label_map = True
            da_label = self.toposub.ds_param.cluster_labels
        else:
            label_map = False
            da_label = None
        te.to_cryogrid(self.downscaled_pts,
                       self.toposub.df_centroids,
                       fname_format=fname_format,
                       path=path,
                       label_map=label_map,
                       snow_partition_method=precip_partition,
                       da_label=da_label,
                       climate_dataset_name=self.config.project.climate,
                       project_author=self.config.project.authors,
                       n_jobs=self._export_jobs())

    def to_fsm(self, fname_format='FSM_pt_*.txt'):
        """
        function to export toposcale output to FSM format, one file per point, written by CPU_cores processes
        """
        te.to_fsm(self.downscaled_pts, self.config.outputs.path / fname_format, n_jobs=self._export_jobs())

    def to_crocus(self, fname_format='CROCUS_pt_*.nc', scale_precip=1):
        """
        function to export toposcale output to crocus format .nc. This functions saves one file per point_name
        
        Args:
            fout_format (str): filename format. point_name is inserted where * is
            scale_precip(float): scaling factor to apply on precipitation. Default is 1
        """
        te.to_crocus(self.downscaled_pts,
                     self.toposub.df_centroids,
                     fname_format=self.config.outputs.path / fname_format,
                     scale_precip=scale_precip,
                     climate_dataset_name=self.config.project.climate,
                     project_author=self.config.project.authors,
                     n_jobs=self._export_jobs())

    def to_surfex(self, 
                  fname_format='FORCING*.nc',
                  scale_precip=1, 
                  year_start=None, 
                  year_end=None):
        """
        function to export toposcale output to surfex format .nc. This functions saves one file per point_name
        
        Args:
            fout_format (str): filename format. point_name is inserted where * is
            scale_precip(float): scaling factor to apply on precipitation. Default is 1
        """
        if year_start is None or year_end is None:
            raise ValueError("Arguments year_start and year_end are required.")
        
        te.to_surfex(self.downscaled_pts,
                     self.toposub.df_centroids,
                     fname_format=self.config.outputs.path / fname_format,
                     scale_precip=scale_precip,
                     climate_dataset_name=self.config.project.climate,
                     project_author=self.config.project.authors,
                     snow_partition_method='continuous',
                     year_start=year_start,
                     year_end=year_end)

    def to_snowmodel(self, fname_format='Snowmodel_stn_*.csv'):
        """
        function to export toposcale output to snowmodel format .ascii, for single station standard

            fout_format: str, filename format. point_name is inserted where * is
        """
        te.to_micromet_single_station(self.downscaled_pts,
                                      self.toposub.df_centroids,
                                      fname_format=self.config.outputs.path / fname_format,
                                      na_values=-9999,
                                      headers=False,
                                      n_jobs=self._export_jobs())

    def to_netcdf(self, file_out='output.nc', variables=None):
        """
        function to export toposcale output to one single generic netcdf format, compressed

        Args:
            file_out (str): name of export file
            variables (list str): list of variable to export. Default exports all variables
        """
        if variables is None:       # the store holds the target variables (outputs.variables and the exports)
            variables = list(self.downscaled_pts.keys())

        out_path = Path(self.config.outputs.path, file_out)

        te.to_netcdf(self.downscaled_pts[variables], out_path, variables)
        logger.info('---> File {} saved'.format(file_out))

    def to_snowpack(self, fname_format='smet_pt_*.smet'):
        """
        function to export toposcale output to FSM format
        """
        te.to_snowpack(self.downscaled_pts, self.config.outputs.path / fname_format)

    def to_geotop(self, fname_format='meteo_*.txt'):
        """
        function to export toposcale output to FSM format
        """
        te.to_geotop(self.downscaled_pts, self.config.outputs.path / fname_format)

    def to_musa(self,
                layout='grid',
                path=None,
                bbox=None,
                stride=1,
                cell_mask=None,
                start=None,
                end=None):
        """
        function to export TopoPyScale output as forcing for MuSA
        MuSA: https://github.com/ealonsogzl/MuSA

        Writes daily forcing files, mask.nc, and DEM.nc ('grid') or points_meta.csv ('points') to path. See
        topo_export.to_musa() for the layouts, files, units and the matching MuSA config.py settings.

        Args:
            layout (str): 'grid' (default): one MuSA cell per DEM cell, var(time, northing, easting) on the DEM grid,
                each cell with the forcing of its TopoSUB cluster. Needs the toposub sampling method.
                'points': one MuSA cell per point or cluster, var(time, y, x) with y = point id and x = [0].
            path (str): output folder. Default: outputs/musa_<layout>
            bbox (list): [xmin, xmax, ymin, ymax] in DEM coordinates, to crop the DEM for layout 'grid'
            stride (int): keep every stride-th DEM cell for layout 'grid'
            cell_mask (array): boolean (y, x) array of the DEM cells to simulate for layout 'grid'
            start (str): first timestep to export. Default: first downscaled timestep
            end (str): last timestep to export. Default: last downscaled timestep

        Returns:
            dict: grid shape, number of cells to simulate, and date_ini, date_end and dt for MuSA's config.py
        """
        if path is None:
            path = self.config.outputs.path / f'musa_{layout}'

        return te.to_musa(ds=self.downscaled_pts,
                          df_pts=self.toposub.df_centroids,
                          ds_param=self.toposub.ds_param,
                          path=path,
                          layout=layout,
                          bbox=bbox,
                          stride=stride,
                          cell_mask=cell_mask,
                          start=start,
                          end=end,
                          n_cores=self.config.project.parallelization.setting.multicore.CPU_cores,
                          climate_dataset_name=self.config.project.climate,
                          project_authors=self.config.project.authors
                          )


class Plotting:
    '''
    Maps of a project (mp.plot): its DEM parameters (ds_param, mp.terrain) and downscaled points (ds_down,
    mp.downscaled), read from the project.
    '''

    def __init__(self, project=None, ds_param=None, ds_down=None):
        self._project = project
        self._own = {'ds_param': ds_param, 'ds_down': ds_down}

    def _value(self, name, step):
        return self._own[name] if self._project is None else self._project._get(step)

    def _store(self, name, step, value):
        if self._project is None:
            self._own[name] = value
        else:
            self._project._set(step, value)

    ds_param = property(lambda self: self._value('ds_param', 'dem_param'),
                        lambda self, v: self._store('ds_param', 'dem_param', v))
    ds_down = property(lambda self: self._value('ds_down', 'downscaling'),
                       lambda self, v: self._store('ds_down', 'downscaling', v))

    def map_variable(self,
                     var='t',
                     time_step=1,
                     time=None,
                     cmap=plt.cm.RdBu_r,
                     hillshade=True,
                     **kwargs):
        # add logic to check ds_down and ds_param exist.
        tpl.map_variable(self.ds_down,
                         self.ds_param,
                         time_step=time_step,
                         time=time,
                         var=var,
                         cmap=cmap,
                         hillshade=hillshade,
                         **kwargs)

    def map_terrain(self, var='elevation', hillshade=True, **kwargs):
        tpl.map_terrain(self.ds_param,
                        var=var,
                        hillshade=hillshade,
                        **kwargs
                        )

    def map_center_clusters(self,
                            background_var='elevation',
                            cmap=plt.cm.viridis,
                            hillshade=True,
                            **kwargs):
        logger.info('to be implemented')

    def map_clusters(self, **kwargs):
        tpl.map_clusters(self.ds_down,
                         self.ds_param,
                         **kwargs)

    def timeseries(self):
        logger.info('To be implemented')

    def solar_geom(self):
        logger.info('To be implemented')

    def horizon(self):
        logger.info('To be implemented')
