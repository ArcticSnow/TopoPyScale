"""The table of config keys (config_schema): defaults, checks, overrides, and its agreement with the documentation."""
import numpy as np
import pytest
import rasterio
import xarray as xr
from rasterio.transform import from_origin

from TopoPyScale import config_check, config_schema as cs
from TopoPyScale import surface_effect as se
from TopoPyScale import toposcale_core as core
from TopoPyScale import topo_scale_zarr as tz
from TopoPyScale import wind


def minimal(**sections):
    cfg = {'project': {'start': '2020-01-01', 'end': '2020-01-31'}, 'dem': {'file': 'dem.tif', 'epsg': 32632},
           'sampling': {'toposub': {'n_clusters': 10}}}
    for k, v in sections.items():
        cfg.setdefault(k, {}).update(v)
    return cfg


def test_schema_lists_the_keys_of_the_reference_config():
    schema = {k.replace(cs.CLIMATE, 'climate.era5') for k in cs.SCHEMA}
    assert schema == config_check.reference_keys()


def test_defaults_agree_with_the_modules():
    assert cs.WIND == wind.DEFAULTS
    assert set(cs.SCHEMA['toposcale.surface_effect.method'].choices) == set(se.METHODS)
    assert set(cs.SCHEMA['toposcale.direct_diffuse'].choices) == set(tz.DIRECT_DIFFUSE)
    assert set(cs.SCHEMA['toposcale.diffuse_model'].choices) == set(core.DIFFUSE_MODELS)
    assert cs.SCHEMA['climate.precip_lapse_rate_max_factor'].default == core.PRECIP_LAPSE_MAX_FACTOR


def test_minimal_config_gets_the_defaults():
    cfg, messages = cs.load_config(minimal())
    assert messages == []
    assert cfg.climate.era5.timestep == '1h' and cfg.climate.era5.zarr_store == 'ERA5.zarr'
    assert cfg.project.parallelization.setting.multicore.CPU_cores == 1
    assert cfg.toposcale.point_block == 100 and cfg.toposcale.time_block is None
    assert cfg.toposcale.wind_downscaling.terrain == 'none'
    assert cfg.outputs.file.zarr_store == 'down.zarr' and cfg.outputs.variables == 'all'
    assert cfg.sampling.toposub.clustering_features == cs.FEATURES
    assert cfg.sampling.points is None          # no section created for keys without a default
    assert cfg.not_a_section is None            # missing keys read as None, as before


def test_empty_yaml_values_take_the_default():
    cfg, _ = cs.load_config(minimal(toposcale={'point_block': None}, outputs={'directory': {}}))
    assert cfg.toposcale.point_block == 100 and cfg.outputs.directory == 'outputs'


def test_every_problem_is_listed_with_a_hint():
    bad = minimal(project={'end': '2019-12-01', 'cpu_cores': 0}, toposcale={'diffuse_model': 'hay-davies',
                  'SW_terrain_albedo': 2, 'physics_checks': 'warn'}, climate={'era5': {'timestep': 'hourly'}})
    del bad['dem']['epsg']
    with pytest.raises(cs.ConfigError) as err:
        cs.load_config(bad)
    msg = str(err.value)
    for part in ['CPU_cores: 0 is below 1', "'hay-davies' is not one of isotropic, hay_davies (did you mean hay_davies?)",
                 'SW_terrain_albedo: 2 is above 1', 'dem.epsg: required', 'physics_checks', 'timestep',
                 'project.end (2019-12-01) is before project.start (2020-01-01)']:
        assert part in msg, part


def test_required_keys_depend_on_the_sampling_method():
    cfg = minimal()
    del cfg['sampling']
    with pytest.raises(cs.ConfigError, match='n_clusters: required'):
        cs.load_config(cfg)
    with pytest.raises(cs.ConfigError, match='csv_file: required'):
        cs.load_config(minimal(sampling={'method': 'points'}))
    cs.load_config(minimal(sampling={'method': 'points', 'points': {'csv_file': 'pts.csv'}}))


def test_numbers_where_a_choice_or_a_number_is_accepted():
    cs.load_config(minimal(toposcale={'LW_terrain_temperature': 265.}))
    cs.load_config(minimal(toposcale={'wind_downscaling': {'surface_blend': 'surface_effect'}}))
    with pytest.raises(cs.ConfigError, match='surface_blend: 1.5 is above 1'):
        cs.load_config(minimal(toposcale={'wind_downscaling': {'surface_blend': 1.5}}))
    with pytest.raises(ValueError, match='helbig downscales the ERA5 10 m wind'):
        cs.load_config(minimal(toposcale={'wind_downscaling': {'terrain': 'helbig'}}))
    cs.load_config(minimal(toposcale={'wind_downscaling': {'terrain': 'helbig', 'surface_blend': 'surface_effect'}}))


def test_python_objects_pass_unchecked():
    hook = xr.DataArray([0.3, 0.6], dims='point_name')
    cfg, _ = cs.load_config(minimal(toposcale={'SW_terrain_albedo': hook}))
    assert cfg.toposcale.SW_terrain_albedo is hook


def test_overrides_as_dotted_keys_or_sections():
    cfg, _ = cs.load_config(minimal(), overrides={'sampling.toposub.n_clusters': 30,
                                                  'toposcale': {'diffuse_model': 'hay_davies'},
                                                  'sampling.toposub.clustering_features': {'elevation': 2}})
    assert cfg.sampling.toposub.n_clusters == 30 and cfg.toposcale.diffuse_model == 'hay_davies'
    assert cfg.sampling.toposub.clustering_features == {'elevation': 2}     # data: replaced, not merged


def test_cpu_cores_alias():
    cfg, messages = cs.load_config(minimal(project={'cpu_cores': 4}))
    assert cfg.project.parallelization.setting.multicore.CPU_cores == 4 and messages == []
    cfg, _ = cs.load_config(minimal(), overrides={'project.cpu_cores': 3})
    assert cfg.project.parallelization.setting.multicore.CPU_cores == 3
    clash = minimal(project={'cpu_cores': 4, 'parallelization': {'setting': {'multicore': {'CPU_cores': 2}}}})
    with pytest.raises(cs.ConfigError, match='disagree'):
        cs.load_config(clash)


def test_unknown_keys_are_still_reported():
    _, messages = cs.load_config(minimal(toposcale={'diffuse_modle': 'isotropic'}))
    assert any('diffuse_modle' in m and 'diffuse_model' in m for m in messages)


def test_topoclass_from_a_dictionary_with_overrides(tmp_path):
    from TopoPyScale.topoclass import Topoclass
    (tmp_path / 'inputs' / 'dem').mkdir(parents=True)
    with rasterio.open(tmp_path / 'inputs' / 'dem' / 'dem.tif', 'w', driver='GTiff', height=4, width=5, count=1,
                       dtype='float32', crs='EPSG:32632', transform=from_origin(400000, 6700400, 100, 100)) as dst:
        dst.write(np.full((1, 4, 5), 1500, 'float32'))
    cfg = minimal(project={'directory': str(tmp_path), 'log_file': False})
    mp = Topoclass(cfg, overrides={'sampling.toposub.n_clusters': 3, 'project.cpu_cores': 2})
    assert mp.config.sampling.toposub.n_clusters == 3
    assert mp.config.project.parallelization.setting.multicore.CPU_cores == 2
    assert mp.config.dem.filepath == tmp_path / 'inputs' / 'dem' / 'dem.tif'
    assert cfg['sampling']['toposub']['n_clusters'] == 10          # the dictionary passed is not changed


def test_default_pressure_levels_from_the_dem(tmp_path):
    dem = tmp_path / 'dem.tif'
    with rasterio.open(dem, 'w', driver='GTiff', height=2, width=2, count=1, dtype='float32', crs='EPSG:32632',
                       transform=from_origin(0, 200, 100, 100), nodata=-9999) as dst:
        dst.write(np.array([[[1200., 2000.], [800., -9999.]]], 'float32'))
    levels, zmax = cs.plevels_for_dem(dem)
    assert zmax == 2000.
    # 2500 m in the standard atmosphere: about 747 hPa, so up to 700 hPa
    assert levels == [700, 750, 775, 800, 825, 850, 875, 900, 925, 950, 975, 1000]
