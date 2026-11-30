"""4000 random pixels of the Finse DEM (seed 0), the reference of analyse_clusters.py: pixels.csv."""
import numpy as np, pandas as pd, rioxarray as rx
d = rx.open_rasterio('inputs/dem/ASTER_Finse.tif').squeeze()
X, Y = np.meshgrid(d.x.values, d.y.values)
k = np.random.default_rng(0).choice(X.size, 4000, replace=False)
pd.DataFrame({'name': [f'p{i:04d}' for i in range(4000)], 'x': X.ravel()[k], 'y': Y.ravel()[k]}).to_csv('pixels.csv', index=False)
