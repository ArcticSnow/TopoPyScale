"""Error of TopoSUB clusters against every pixel downscaled on its own (4000 random pixels), Finse Oct-Dec 2018."""
import numpy as np, pandas as pd, xarray as xr
pix = xr.open_zarr('outputs/pixels/downscaled/down.zarr').load()
pts = pd.read_csv('pixels.csv')
VARS = {'t': ('Air temperature', '°C', 1, -273.15), 'SW': ('Shortwave', 'W/m²', 1, 0), 'LW': ('Longwave', 'W/m²', 1, 0),
        'ws': ('Wind speed', 'm/s', 1, 0), 'tp': ('Precipitation', 'mm over 3 months', None, 0)}
ref = pix.sel(point_name=pts.name.values)
rows = []
spread = {}
for n in [15, 50, 200, 1000]:
    par = xr.open_dataset(f'outputs/c{n}/ds_param.nc')
    ind = par.point_ind.sel(x=xr.DataArray(pts.x.values, dims='p'), y=xr.DataArray(pts.y.values, dims='p'),
                            method='nearest').values
    cl = xr.open_zarr(f'outputs/c{n}/downscaled/down.zarr').load()
    cl = cl.isel(point_name=pd.Index(cl.point_ind.values).get_indexer(ind))
    elev = np.abs(cl.elevation.values - ref.elevation.values)
    row = {'clusters': n, 'elevation |error| (m), mean': elev.mean()}
    for v, (label, unit, _, off) in VARS.items():
        a, b = cl[v].values, ref[v].values
        if v == 'tp':
            ma, mb = a.sum(1), b.sum(1)
        else:
            ma, mb = a.mean(1), b.mean(1)
        e = ma - mb
        row[f'{v} period: RMSE'] = np.sqrt((e ** 2).mean())
        row[f'{v} period: p95 |e|'] = np.percentile(np.abs(e), 95)
        if v != 'tp':
            row[f'{v} hourly: RMSE'] = np.sqrt(((a - b) ** 2).mean())
        spread[v] = (mb.std(), mb.min() + off, mb.max() + off)
    rows.append(row)
out = pd.DataFrame(rows).set_index('clusters').T
pd.set_option('display.width', 200)
print(out.round(2))
print('\nspread of the pixel values (std, min, max of the period means / sums):')
for v, s in spread.items():
    print(f'  {v}: std {s[0]:.2f}, {s[1]:.2f} to {s[2]:.2f}')
