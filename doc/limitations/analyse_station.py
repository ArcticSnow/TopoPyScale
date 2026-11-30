"""Finsevatne (SN25830), Oct-Dec 2018, against MET Norway observations: air temperature by observed wind, wind,
precipitation; default options, liston_elder wind factors and the redcapp surface effect."""
import glob
import numpy as np, pandas as pd, xarray as xr
obs_all = pd.concat(map(pd.read_pickle, sorted(glob.glob('inputs/obs/metno*.pckl'))))
st = 'SN25830'


def observed(element, freq='1h', how='mean'):
    o = obs_all[(obs_all.sourceId == f'{st}:0') & (obs_all.elementId == element)]
    s = o.set_index(pd.to_datetime(o.referenceTime).dt.tz_localize(None)).value.sort_index()
    return getattr(s.resample(freq), how)()


def scores(sim, obs):
    d = pd.concat({'s': sim, 'o': obs}, axis=1, join='inner').dropna()
    e = d.s - d.o
    return dict(bias=e.mean(), rmse=np.sqrt((e ** 2).mean()), r=np.corrcoef(d.s, d.o)[0, 1], n=len(d),
                sim=d.s.mean(), obs=d.o.mean(), sim_sum=d.s.sum(), obs_sum=d.o.sum())


ws_obs, t_obs = observed('wind_speed'), observed('air_temperature')
p_obs = observed('sum(precipitation_amount PT12H)', freq='7D', how='sum')
rows = []
for run in ['st_default', 'st_liston', 'st_redcapp']:
    df = xr.open_zarr(f'outputs/{run}/downscaled/down.zarr').sel(point_name=st).load().to_dataframe()
    rows.append({'run': run, 'var': 'ws', **scores(df.ws, ws_obs)})
    rows.append({'run': run, 'var': 't', **scores(df.t - 273.15, t_obs)})
    rows.append({'run': run, 'var': 'tp 7 days', **scores(df.tp.resample('7D').sum(), p_obs)})
    d = pd.concat({'e': df.t - 273.15 - t_obs, 'w': ws_obs}, axis=1).dropna()
    for lo, hi in [(0, 2), (2, 5), (5, 99)]:
        sel = d[(d.w >= lo) & (d.w < hi)]
        print(f'{run}: t error with observed wind {lo}-{hi} m/s: bias {sel.e.mean():+.2f} °C over {len(sel)} hours')
print(pd.DataFrame(rows).round(2).to_string(index=False))
