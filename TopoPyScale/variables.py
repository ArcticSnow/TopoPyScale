"""
What it takes to downscale each variable.

The TopoSCALE equations (toposcale_core.downscale_block) compute each downscaled variable from ERA5 fields, from
parameters of the DEM at the points, from the solar geometry and horizons, and from other downscaled variables. The
table RULES gives these dependencies; resolve() follows them from the target variables of a project
(outputs.variables in config.yml) and its options, and returns what the workflow needs:

- the variables to downscale and store (targets), and those to compute on the way (compute),
- the ERA5 fields to fetch and read (pressure levels and surface),
- the DEM parameters to compute (the sky view factor is the slow one), whether horizons and the solar geometry are
  needed.

A target variable that needs no shortwave skips the horizons and the solar geometry; one that needs no surface field
skips the hourly surface requests of ERA5. Each variable is computed by the same equations whatever the targets:
downscaled alone, it is the same, value for value, as downscaled with all the others.

S. Filhol, J. Fiddes and contributors
"""
from dataclasses import dataclass, field

# downscaled variables, in the order of the store (topo_scale_zarr.varout_default)
OUTPUTS = ['t', 'u', 'v', 'q', 'p', 'tp', 'precip_lapse_rate', 'wd', 'ws', 'w', 'vp', 'cse',
           'LW', 'SW', 'SW_direct', 'SW_diffuse', 'cos_illumination']
SHORTWAVE = ('SW', 'SW_direct', 'SW_diffuse', 'cos_illumination', 'SW_terrain')
LONGWAVE = ('LW', 'cse')
SURFACE_DIAGNOSTICS = ('t_pl', 'dT_surf', 'dTd_surf')
PHASE = ('snowfall', 'rainfall')        # split of tp, with toposcale.precip_phase
# every variable a project can ask for
KNOWN = OUTPUTS + list(PHASE) + ['SW_terrain'] + list(SURFACE_DIAGNOSTICS)
# ERA5 fields, short names, in the order the downscaling reads them
PLEV = ['z', 't', 'q', 'u', 'v']
SURF = ['z_surf', 'sp', 't2m', 'd2m', 'tp', 'ssrd', 'strd', 'fdir', 'u10', 'v10']


@dataclass(frozen=True)
class Rule:
    """What a downscaled variable is computed from."""
    uses: tuple = ()        # other downscaled variables
    plev: tuple = ()        # ERA5 pressure-level fields
    surf: tuple = ()        # ERA5 surface fields
    dem: tuple = ()         # DEM parameters at the points (elevation is always there)
    solar: bool = False     # solar geometry, and the horizons of the points for the terrain shading


_SW = Rule(uses=('p',), surf=('ssrd', 'sp'), dem=('slope', 'aspect', 'svf'), solar=True)
_LW = Rule(uses=('t', 'q', 'p'), surf=('strd', 't2m', 'd2m', 'sp'), dem=('svf', 'slope'))
RULES = {
    't': Rule(plev=('z', 't')),                     # interpolated between the levels bracketing the point
    'p': Rule(plev=('z', 't')),                     # hypsometric equation from the level above the point
    'q': Rule(plev=('z', 'q')),
    'u': Rule(plev=('z', 'u')),
    'v': Rule(plev=('z', 'v')),
    'ws': Rule(uses=('u', 'v')),
    'wd': Rule(uses=('u', 'v')),
    'w': Rule(uses=('q',)),                         # mixing ratio
    'vp': Rule(uses=('q', 'p')),                    # vapour pressure
    'tp': Rule(surf=('tp', 'z_surf')),              # ERA5 precipitation, lapse rate from the elevation difference
    'precip_lapse_rate': Rule(surf=('tp', 'z_surf')),
    'LW': _LW,                                      # ERA5 longwave scaled by the emissivity at the point
    'cse': _LW,                                     # clear-sky emissivity
    'SW': _SW, 'SW_direct': _SW, 'SW_diffuse': _SW, 'cos_illumination': _SW, 'SW_terrain': _SW,
}
# the surface effect corrects t and q together, from the ERA5 2 m fields and the levels at the ERA5 surface
_SURFACE = Rule(uses=('t', 'q', 'p'), plev=('z', 't', 'q'), surf=('z_surf', 't2m', 'd2m', 'sp'))
for _v in SURFACE_DIAGNOSTICS:
    RULES[_v] = _SURFACE


@dataclass
class Needs:
    """What a set of target variables takes, from resolve()."""
    targets: list = field(default_factory=list)      # downscaled and stored, in store order
    compute: set = field(default_factory=set)        # computed, targets and the variables they are computed from
    plev: list = field(default_factory=list)         # ERA5 pressure-level fields (short names)
    surf: list = field(default_factory=list)         # ERA5 surface fields (short names)
    dem: set = field(default_factory=set)            # DEM parameters: slope, aspect, svf
    solar: bool = False                              # solar geometry and horizons
    added: dict = field(default_factory=dict)        # variables added to the targets, and why

    @property
    def horizons(self):
        return self.solar

    @property
    def svf(self):
        return 'svf' in self.dem

    def describe(self):
        """Lines saying what the targets take."""
        lines = [f'downscaled: {", ".join(self.targets)}']
        for why, names in self.added.items():
            lines.append(f'added for {why}: {", ".join(names)}')
        lines.append('ERA5 pressure levels: ' + (', '.join(self.plev) or 'none'))
        lines.append('ERA5 surface: ' + (', '.join(v for v in self.surf) or 'none'))
        lines.append('DEM parameters: ' + ', '.join(['elevation'] + sorted(self.dem)))
        lines.append('horizons and solar geometry: ' + ('yes' if self.solar else 'not needed'))
        return lines


def targets_of(variables):
    """The target variables of outputs.variables: 'all' (or None) is every variable of OUTPUTS."""
    if variables in (None, 'all', ['all'], ('all',)):
        return list(OUTPUTS)
    if isinstance(variables, str):
        variables = [variables]
    return list(variables)


def unknown(variables):
    """Names of outputs.variables that are not downscaled variables."""
    return [v for v in targets_of(variables) if v not in KNOWN]


def resolve(variables='all', surface_effect=False, diagnostics=False, wind_blend=False, wind_terrain='none',
            direct_diffuse='empirical', terrain_albedo=False, exports=(), features=(), precip_phase='none'):
    """
    What it takes to downscale the target variables.

    Args:
        variables: outputs.variables: 'all', or a list of downscaled variables (KNOWN)
        surface_effect (bool): toposcale.surface_effect corrects t and q (method redcapp or dreamit)
        diagnostics (bool): the surface-effect diagnostics (t_pl, dT_surf, dTd_surf) are stored with t, q or LW,
            with or without the correction
        wind_blend (bool): wind blended with the ERA5 10 m wind
        wind_terrain (str): terrain modification of the wind (none; liston_elder: slope and aspect of the points;
            helbig: the 10 m wind). True: liston_elder
        direct_diffuse (str): 'era5': the direct/diffuse split of the shortwave from the ERA5 direct radiation
        terrain_albedo (bool): the terrain reflects shortwave (SW_terrain stored with the shortwave)
        exports (iterable): (name, variables it needs) of the exports of the project
        features (iterable): clustering features (their DEM parameters are needed)
        precip_phase (str): toposcale.precip_phase.method: 'none', or the temperature splitting tp into snowfall and
            rainfall ('wet_bulb': also p and q; 'air_temperature'), stored with tp

    Returns:
        Needs
    """
    wind_terrain = {True: 'liston_elder', False: 'none', None: 'none'}.get(wind_terrain, wind_terrain)
    targets = targets_of(variables)
    bad = unknown(targets)
    if bad:
        raise ValueError(f'outputs.variables: {", ".join(bad)} not downscaled variables ({", ".join(KNOWN)})')
    if not (surface_effect or diagnostics) and any(v in SURFACE_DIAGNOSTICS for v in targets):
        raise ValueError(f'outputs.variables: {", ".join(SURFACE_DIAGNOSTICS)} are diagnostics of the surface '
                         f'effect: set toposcale.surface_effect.method or diagnostics')
    precip_phase = str(precip_phase or 'none').lower()
    if precip_phase == 'none' and any(v in PHASE for v in targets):
        raise ValueError(f'outputs.variables: {", ".join(PHASE)} split tp by temperature: set '
                         f'toposcale.precip_phase.method')
    added = {}

    def add(names, why):
        new = [v for v in names if v not in targets]
        if new:
            targets.extend(new)
            added.setdefault(why, []).extend(new)

    for name, needed in exports:
        add(needed, f'the {name} export')
    if precip_phase != 'none' and 'tp' in targets:
        add(list(PHASE), 'toposcale.precip_phase')
    if terrain_albedo and any(v in SHORTWAVE for v in targets):
        add(['SW_terrain'], 'SW_terrain_albedo')
    if diagnostics and any(v in targets for v in ('t', 'q') + LONGWAVE):
        add(list(SURFACE_DIAGNOSTICS), 'the surface-effect diagnostics')

    compute, todo = set(), list(targets)
    while todo:
        v = todo.pop()
        if v in compute:
            continue
        compute.add(v)
        todo.extend(_rule(v, surface_effect, wind_blend or wind_terrain != 'none', precip_phase).uses)
    plev, surf, dem, solar = set(), set(), set(), False
    for v in compute:
        r = _rule(v, surface_effect, wind_blend or wind_terrain != 'none', precip_phase)
        plev.update(r.plev)
        surf.update(r.surf)
        dem.update(r.dem)
        solar = solar or r.solar
        if v in ('u', 'v'):
            if wind_blend or wind_terrain == 'helbig':
                surf.update(('u10', 'v10'))
            if wind_terrain == 'liston_elder':
                dem.update(('slope', 'aspect'))
        if v in SHORTWAVE and direct_diffuse == 'era5':
            surf.add('fdir')
    for f in features:
        dem.update({'aspect_cos': ('aspect',), 'aspect_sin': ('aspect',), 'slope': ('slope',),
                    'svf': ('svf',)}.get(f, ()))
    order = OUTPUTS + list(PHASE) + ['SW_terrain'] + list(SURFACE_DIAGNOSTICS)
    return Needs(targets=sorted(set(targets), key=order.index), compute=compute,
                 plev=[v for v in PLEV if v in plev], surf=[v for v in SURF if v in surf], dem=dem, solar=solar,
                 added=added)


def _rule(v, surface_effect, wind_options, precip_phase='none'):
    """
    Rule of v with the options: the surface effect corrects t and q together, the wind options (blending,
    terrain factors) change the wind vector, u and v together, and the split of tp into snowfall and rainfall takes
    the air temperature, and with wet_bulb also the pressure and humidity.
    """
    if v in PHASE:
        return Rule(uses=('tp', 't', 'p', 'q') if precip_phase == 'wet_bulb' else ('tp', 't'))
    if surface_effect and v in ('t', 'q'):
        base = RULES[v]
        return Rule(uses=tuple(set(base.uses) | set(_SURFACE.uses) - {v}),
                    plev=tuple(set(base.plev) | set(_SURFACE.plev)), surf=_SURFACE.surf)
    if wind_options and v in ('u', 'v'):
        return Rule(uses=('v',) if v == 'u' else ('u',), plev=('z', 'u', 'v'))
    return RULES[v]


def from_config(config, exports=None):
    """
    What the project of a configuration takes: resolve() with its outputs.variables, options, exports and
    clustering features.

    Args:
        config: configuration of Topoclass (config_schema.load_config)
        exports (list): (name, variables) of the exports. Default: those of outputs.exports (topo_export.EXPORTS)
    """
    from munch import DefaultMunch
    if not isinstance(config, DefaultMunch):     # configurations built in Python, possibly without some sections
        config = DefaultMunch.fromDict(dict(config), None)
    ts = config.toposcale or DefaultMunch()
    se = ts.surface_effect or {}
    wind = ts.wind_downscaling or {}
    blend = wind.get('surface_blend', 0) or 0
    outputs, sampling = config.outputs or DefaultMunch(), config.sampling or DefaultMunch()
    if exports is None:
        from TopoPyScale import topo_export as te
        exports = [(name, te.EXPORT_VARIABLES.get(name, ())) for name, _ in te.parse_exports(outputs.exports)]
    method = str(sampling.method or 'toposub').lower()
    toposub = sampling.toposub or {}
    features = list((toposub.get('clustering_features') or {}).keys()) \
        if method in ('toposub', 'cluster', 'clusters') else []
    albedo = 0. if ts.SW_terrain_albedo is None else ts.SW_terrain_albedo     # a number, or a DataArray hook
    variables = config.outputs.variables if config.outputs else 'all'
    return resolve(variables,
                   surface_effect=str(se.get('method', 'none') or 'none').lower() != 'none',
                   diagnostics=bool(se.get('diagnostics')),
                   wind_blend=blend == 'surface_effect' or (not isinstance(blend, str) and blend > 0),
                   wind_terrain=str(wind.get('terrain', 'none') or 'none').lower(),
                   direct_diffuse=str(ts.direct_diffuse or 'empirical').lower(),
                   terrain_albedo=not isinstance(albedo, (int, float)) or albedo > 0,
                   exports=exports, features=features,
                   precip_phase=str((ts.precip_phase or {}).get('method', 'none') or 'none').lower())
