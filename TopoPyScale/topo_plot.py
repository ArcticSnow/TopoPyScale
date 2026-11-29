"""
Collectio of plotting functions for TopoPyScale
S. Filhol, December 2021

"""

import matplotlib.pyplot as plt
from matplotlib.colors import LightSource
import xarray as xr
import logging

logger = logging.getLogger(__name__)

def map_terrain(ds_param,
                var='elevation',
                hillshade=True,
                cmap=plt.cm.viridis,
                **kwargs):
    '''
    Function to plot terrain parameters

    Args:
        ds_param:
        var:
        hillshade:

    Returns:

    '''
    plt.figure()
    alpha=1
    if hillshade:
        ls = LightSource(azdeg=315, altdeg=45)
        shade = ls.hillshade(ds_param.elevation.values, vert_exag=0.5,
                             dx=ds_param.x.diff('x')[0].values,
                             dy=ds_param.y.diff('y')[0].values,
                             fraction=1.0)


        plt.imshow(shade,
                   extent=[ds_param.x.min(), ds_param.x.max(), ds_param.y.min(), ds_param.y.max()],
                   cmap=plt.cm.gray)
        alpha=0.5
    plt.imshow(ds_param[var],
               cmap=cmap,
               extent=[ds_param.x.min(), ds_param.x.max(), ds_param.y.min(), ds_param.y.max()],
               alpha=alpha, **kwargs)
    plt.colorbar(label=var)
    plt.show()


def _on_map(da, ds_param):
    """Values of the points (point_name) on the grid of ds_param: each cell gets the value of its point."""
    # the coordinates of the points (x, y, elevation... of the zarr store) would clash with those of the grid
    da = da.drop_vars([c for c in da.coords if c not in da.dims])
    # read lazy data (the zarr store, ds_param.nc) once: selected cell by cell, it is read again for each block
    # (40 s instead of 1 s for 100 clusters of a 30 m DEM)
    return da.compute().sel(point_name=ds_param.point_name.compute())


def map_variable(ds_down,
                 ds_param,
                 time_step=None,
                 time=None,
                 var=None,
                 ax=None,
                 cmap=plt.cm.RdBu_r,
                 hillshade=True,
                 **kwargs):
    """
    Function to plot unclustered downscaled points given that each point corresponds to a cluster label

    Args:
        ds_down (dataset): TopoPyScale downscaled point object with coordinates (time, point_name). Can be single variable or multiple
        ds_param (dataset): TopoPyScale toposub dataset with coordinates (x,y)
        time_step (int): (optional) time step to plot.
        time (str): (optional) time slice to plot. time overule time_step
        var (str): variable from ds_down to plot. e.g. 't' for temperature if ds_down has more than one variable
        cmap (obj): pyplot colormap object
        hillshade (bool): add terrain hillshade in background
        **kwargs: kwargs to pass to imshow() in dict format.

    TODO:
    - if temperature, divergent colorscale around 0degC
    """
    if ax is None:
        fig, ax = plt.subplots(1,1)

    if time is None and time_step is not None:
        ds = ds_down.isel(time=time_step)
    elif time is not None and time_step is None:
        ds = ds_down.sel(time=time)
    elif type(ds_down) is xr.DataArray:
        ds = ds_down.to_dataset()
    else:
        ds = ds_down

    if var=='t':
        logger.info('Suggestion: use divergent colormap plt.cm.RdBl_r centered around 0C')

    alpha=1
    if hillshade:
        ls = LightSource(azdeg=315, altdeg=45)
        shade = ls.hillshade(ds_param.elevation.values, vert_exag=0.5,
                             dx=ds_param.x.diff('x')[0].values,
                             dy=ds_param.y.diff('y')[0].values,
                             fraction=1.0)
        ax.imshow(shade,
                   extent=[ds_param.x.min(), ds_param.x.max(), ds_param.y.min(), ds_param.y.max()],
                   cmap=plt.cm.gray)
        alpha=0.5

    if len(list(ds.keys()))==1:
        var = list(ds.keys())[0]
    _on_map(ds[var], ds_param).plot.imshow(alpha=alpha, cmap=cmap, **kwargs)


    return ax

def map_clusters(ds_down,
                 ds_param,
                 df_centroids=None,
                 **kwargs):
    _on_map(ds_down.point_name, ds_param).plot.imshow(**kwargs)
    if df_centroids is not None:
        plt.scatter(df_centroids.x, df_centroids.y, c='k', s=2)
