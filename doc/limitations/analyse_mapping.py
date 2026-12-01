"""
Crisp against fuzzy mapping of the clusters (sampling.toposub.mapping), with Topoclass.to_grid: the 3-month means (total
for precipitation) of the 4000 pixels downscaled one by one, against the values the clusters give them. Run after
the runs of run_all.sh.
"""
import numpy as np, pandas as pd, xarray as xr
from TopoPyScale import topoclass as tc

pts = pd.read_csv('pixels.csv')
ref = xr.open_zarr('outputs/pixels/downscaled/down.zarr').sel(point_name=pts.name.values).load()
at = dict(x=xr.DataArray(pts.x.values, dims='p'), y=xr.DataArray(pts.y.values, dims='p'), method='nearest')
rows = []
for n in [15, 50, 200, 1000]:
    mp = tc.Topoclass('config.yml', overrides={'outputs.directory': f'outputs/c{n}', 'sampling.toposub.n_clusters': n,
                                               'project.log_file': False, 'project.verbose': False})
    down = mp.downscaled
    for mapping in ['crisp', 'fuzzy']:
        row = {'clusters': n, 'mapping': mapping}
        for v in ['t', 'SW', 'LW', 'ws', 'tp']:
            stat = (down[v].sum('time') if v == 'tp' else down[v].mean('time')).load()
            truth = (ref[v].sum('time') if v == 'tp' else ref[v].mean('time')).values
            est = mp.to_grid(stat, mapping=mapping).sel(**at).values
            row[v] = np.sqrt(np.nanmean((est - truth) ** 2))
        # hourly shortwave, by blocks of time steps
        err, count = 0., 0
        for a in range(0, down.sizes['time'], 500):
            sw = mp.to_grid(down.SW.isel(time=slice(a, a + 500)).load(), mapping=mapping).sel(**at).values
            d = sw - ref.SW.isel(time=slice(a, a + 500)).transpose('time', 'point_name').values
            err, count = err + np.nansum(d ** 2), count + np.isfinite(d).sum()
        row['SW hourly'] = np.sqrt(err / count)
        rows.append(row)
print(pd.DataFrame(rows).set_index(['clusters', 'mapping']).round(2).to_string())
